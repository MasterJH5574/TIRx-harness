//! Lane groups: the split build of a kernel whose normal run ended in a deadlock.
//!
//! A warp is one task, so a wait inside a branch also stops the lanes outside
//! that branch. PTX schedules the threads of a warp independently (PTX ISA,
//! 3.2 Independent Thread Scheduling): those lanes run on and may send the
//! awaited signal. With `split_lane_groups` set, a varying branch that can wait
//! runs as two parts that take turns: the lanes that take the branch and the
//! lanes that do not. Each part also runs the statements after the branch, up to
//! the first one that does not act for each thread alone (`Schema::acts_per_thread`)
//! or that defines a value used later. There both parts join.
//!
//! The end of a block is no such point: the lanes go on with what follows the `if`
//! or scope around it (`Continuation`), however many of them end there. Only the end
//! of a loop body is one, because the lanes that go on would enter the next iteration.
//!
//! A part never executes an instruction of the whole warp, so nothing that must
//! wait for all lanes is passed by some of them. The engine is told what follows
//! the join (`Next`): a part that stands there may be held back by the simulation
//! alone, and then a wait of the other part does not prove a deadlock.

use tvm_tirx::ir::{
    CallObj, EvaluateObj, IfObj, RegionStmtObj, ReturnObj, SeqStmtObj, Stmt, TensorLoadObj,
    WhileObj,
};
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::ObjectRefCore;

use super::super::analyze::topology::LAUNCH_THREAD;
use super::super::analyze::util::{ffi_text, oref, same, scalar_bind, unsupported, AResult, IdSet};
use super::{abi, ControlProvenance, Emitter, RustValue, SplitHelper, Uniformity};
use crate::decode::{call_name, projected_buffer, tensor_decl, DECL_TENSOR};

/// Splits inside each other, at most. Every branch of a block that can wait splits
/// the lanes once more; the branches after this many stay whole. The engine numbers
/// at most 62 levels.
const MAX_DEPTH: usize = 48;

/// The same with the splits inside the statements that a part goes on with.
const MAX_LEVELS: usize = 60;

/// What the lanes of a block do after it, as far as the split knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    KernelEnd,
    /// This synchronization, which needs every lane of the warp.
    AllLanes(&'static str),
    /// Something else: the simulation runs all lanes together from there.
    Other,
}

impl Next {
    fn code(self) -> String {
        let meet = match self {
            Self::KernelEnd => "KernelEnd".to_owned(),
            Self::AllLanes(name) => format!("AllLanes({name:?})"),
            Self::Other => "Simulation".to_owned(),
        };
        format!("v2::control::LaneGroupsMeet::{meet}")
    }
}

/// What the lanes of a block run after its end, before they do `next`: the statements
/// behind the `if` or scope around the block. They are one helper, called at every
/// place where lanes leave the block, so nesting does not multiply the code.
#[derive(Clone)]
pub struct Continuation {
    helper: SplitHelper,
    /// The variable behind each argument that passes one, by the argument's name.
    variables: Vec<(String, ObjectRef)>,
    next: Next,
    /// Splits inside each other in the helper.
    levels: usize,
}

/// Synchronizations no thread passes before every lane of its warp has arrived.
const NEEDS_ALL_LANES: &[(&str, &str)] = &[
    ("tirx.cuda.cluster_sync", "cluster_sync"),
    ("tirx.cuda.cta_sync", "cta_sync"),
    ("tirx.cuda.grid_sync", "grid_sync"),
    ("tirx.cuda.warp_sync", "warp_sync"),
    ("tirx.cuda.warpgroup_sync", "warpgroup_sync"),
];

impl<'a> Emitter<'a> {
    pub fn splits_lane_groups(&self) -> bool {
        self.split_thresholds.split_lane_groups > 0
    }

    fn acts_per_thread(&self, stmt: &Stmt) -> AResult<bool> {
        for node in crate::post_order_nodes(oref(stmt.clone()))?.iter() {
            if node.downcast_ref::<ReturnObj>().is_some() {
                return Ok(false);
            }
            let Some(name) = call_name(&node)? else {
                continue;
            };
            let known = if self.ctx.schema.registered_ops.contains_key(&name) {
                self.ctx.schema.acts_per_thread(&name)
            } else {
                // A declaration runs nothing: its storage exists from the launch on.
                matches!(name.as_str(), DECL_TENSOR | "tirx.alloc_tensor")
                    || projected_buffer(&node)?.is_some()
            };
            if !known {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// What follows the first `at` statements of a block that goes on with `after`.
    fn next(
        &self,
        statements: &[Stmt],
        at: usize,
        after: Option<&Continuation>,
    ) -> AResult<Next> {
        let Some(stmt) = statements.get(at) else {
            return Ok(if after.is_some() { Next::Other } else { self.after_block });
        };
        let name = match stmt.downcast_ref::<EvaluateObj>() {
            Some(evaluate) => call_name(&oref(evaluate.value.clone()))?,
            None => None,
        };
        Ok(NEEDS_ALL_LANES
            .iter()
            .find(|(op, _)| Some(*op) == name.as_deref())
            .map_or(Next::Other, |(_, name)| Next::AllLanes(name)))
    }

    /// Emit something inside the current block after which its lanes do `next`.
    pub fn with_next<T>(&mut self, next: Next, emit: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.after_block, next);
        let result = emit(self);
        self.after_block = outer;
        result
    }

    /// Whether a lane can stop in `stmt` until another thread acts.
    fn can_wait(&self, stmt: &Stmt) -> AResult<bool> {
        for node in crate::post_order_nodes(oref(stmt.clone()))?.iter() {
            if node.downcast_ref::<WhileObj>().is_some()
                || call_name(&node)?.is_some_and(|name| name.starts_with("tirx.cuda.mbarrier_wait"))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The scalar or tensor `stmt` defines for the statements after it.
    fn defined(&self, stmt: &Stmt) -> AResult<Option<ObjectRef>> {
        Ok(match scalar_bind(stmt) {
            Some(bind) => Some(oref(bind.var.clone())),
            None => tensor_decl(stmt)?.map(|(tensor, _)| oref(tensor)),
        })
    }

    /// Which of `statements` can move before the branch: definitions that neither
    /// read memory, call anything, nor use a definition that stays.
    fn movable_binds(&self, statements: &[Stmt]) -> AResult<Vec<bool>> {
        let mut staying = IdSet::default();
        let mut movable = Vec::new();
        for stmt in statements {
            let mut moves = scalar_bind(stmt).is_some();
            if let Some(bind) = scalar_bind(stmt) {
                for node in crate::post_order_nodes(oref(bind.value.clone()))?.iter() {
                    moves &= node.downcast_ref::<TensorLoadObj>().is_none()
                        && node.downcast_ref::<CallObj>().is_none()
                        && !staying.contains(&node);
                }
            }
            if !moves {
                if let Some(var) = self.defined(stmt)? {
                    staying.add(var);
                }
            }
            movable.push(moves);
        }
        Ok(movable)
    }

    /// The end of the statements from `start` that both groups run after the
    /// branch: per-thread ones that define nothing used after the join.
    fn lane_group_end(&self, statements: &[Stmt], start: usize) -> AResult<usize> {
        let mut end = start;
        while end < statements.len() && self.acts_per_thread(&statements[end])? {
            end += 1;
        }
        let movable = self.movable_binds(&statements[start..end])?;
        let mut used = IdSet::default();
        let use_all = |statements: &[Stmt], used: &mut IdSet| -> AResult<()> {
            for stmt in statements {
                for node in crate::post_order_nodes(oref(stmt.clone()))?.iter() {
                    used.add(node.clone());
                }
            }
            Ok(())
        };
        use_all(&statements[end..], &mut used)?;
        for index in (start..end).rev() {
            let Some(var) = self.defined(&statements[index])? else {
                continue;
            };
            if !movable[index - start] && used.contains(&var) {
                use_all(&statements[index..end], &mut used)?;
                end = index;
            }
        }
        // A definition before the join has no user left in the groups. It can wait for the
        // join unless it reads one that stays in them.
        while end > start && end < statements.len() && movable[end - 1 - start] {
            end -= 1;
        }
        Ok(end)
    }

    /// Whether `stmt` is a branch whose sides may have to run in turns.
    fn may_split_lane_groups(&mut self, stmt: &Stmt) -> AResult<bool> {
        Ok(self.lane_group_depth < MAX_DEPTH
            && stmt.downcast_ref::<IfObj>().is_some()
            && !self.contains_current_loop_transfer(stmt)?
            && self.acts_per_thread(stmt)?
            && self.can_wait(stmt)?)
    }

    /// The statements of `stmt` if it only groups them; otherwise `stmt`.
    fn block(stmt: &Stmt) -> Vec<Stmt> {
        if let Some(region) = stmt.downcast_ref::<RegionStmtObj>() {
            if ffi_text(&region.op.name) != LAUNCH_THREAD {
                return Self::block(&Stmt::from(region.body.clone()));
            }
        }
        match stmt.downcast_ref::<SeqStmtObj>() {
            Some(sequence) => sequence.seq.iter().cloned().collect(),
            None => vec![stmt.clone()],
        }
    }

    /// Whether lanes may leave `statements` while other lanes still wait in them: a
    /// branch splits, and nothing after it needs all lanes.
    fn splits_until_end(&mut self, statements: &[Stmt]) -> AResult<bool> {
        for stmt in statements.iter().rev() {
            if self.may_split_lane_groups(stmt)? || self.ends_split(stmt)? {
                return Ok(true);
            }
            if !self.acts_per_thread(stmt)? {
                return Ok(false);
            }
        }
        Ok(false)
    }

    /// Whether `stmt` is an `if` or a scope that contains a block of that kind.
    fn ends_split(&mut self, stmt: &Stmt) -> AResult<bool> {
        let blocks: Vec<Stmt> = if let Some(branch) = stmt.downcast_ref::<IfObj>() {
            let else_case = branch.else_case.clone().map(Stmt::from);
            [Stmt::from(branch.then_case.clone())].into_iter().chain(else_case).collect()
        } else if Self::block(stmt).first().is_some_and(|first| !same(first, stmt)) {
            vec![stmt.clone()]
        } else {
            return Ok(false);
        };
        // Lanes that leave the loop or the kernel do not go on after `stmt`.
        if self.contains_current_loop_transfer(stmt)?
            || crate::post_order_nodes(oref(stmt.clone()))?
                .iter()
                .any(|node| node.downcast_ref::<ReturnObj>().is_some())
        {
            return Ok(false);
        }
        for block in blocks {
            if self.splits_until_end(&Self::block(&block))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The statements of one block and then `after`, with every branch that can wait
    /// split into lane groups. What lies between two such branches becomes helpers of
    /// bounded size, as in the normal build. The caller owns the scope.
    pub fn emit_lane_group_sequence(
        &mut self,
        statements: &[Stmt],
        previous_sequence_stmt: Option<&Stmt>,
        after: Option<&Continuation>,
    ) -> AResult<()> {
        let mut previous = previous_sequence_stmt.cloned();
        let mut index = 0;
        while index < statements.len() {
            let (mut next, went_on) =
                self.emit_lane_group_stmt(statements, index, previous.as_ref(), after)?;
            if went_on {
                return Ok(());
            }
            if next == index {
                // The next branch that may split has to see the statements after it.
                let mut end = index + 1;
                while end < statements.len()
                    && !self.may_split_lane_groups(&statements[end])?
                    && !self.ends_split(&statements[end])?
                {
                    end += 1;
                }
                next += self.with_next(Next::Other, |emitter| {
                    emitter.emit_inner_async_run(&statements[..end], index, previous.as_ref())
                })?;
            }
            if next == index {
                let after = self.next(statements, index + 1, after)?;
                self.with_next(after, |emitter| {
                    emitter.emit_stmt(&statements[index], previous.as_ref())
                })?;
                next += 1;
            }
            index = next;
            previous = Some(statements[index - 1].clone());
        }
        if let Some(after) = after {
            self.emit_continuation(after);
        }
        Ok(())
    }

    /// Emit the `if` or scope at `index` and what its lanes run after it: the
    /// statements up to the join and, if these reach the end of the block, `after`.
    /// Returns the next statement, or `index` when nothing was emitted, and whether
    /// `after` was run.
    pub fn emit_lane_group_stmt(
        &mut self,
        statements: &[Stmt],
        index: usize,
        previous: Option<&Stmt>,
        after: Option<&Continuation>,
    ) -> AResult<(usize, bool)> {
        let stmt = &statements[index];
        let levels = after.map_or(0, |after| after.levels);
        let splits = self.may_split_lane_groups(stmt)?
            && self.lane_group_depth + 1 + levels <= MAX_LEVELS;
        let ends_split = self.ends_split(stmt)?;
        if !splits && !ends_split {
            return Ok((index, false));
        }
        let mut end = self.lane_group_end(statements, index + 1)?;
        for (at, child) in statements[index + 1..end].iter().enumerate() {
            if self.contains_current_loop_transfer(child)? {
                end = index + 1 + at;
                break;
            }
        }
        let carried = after.filter(|_| end == statements.len());
        let meet = match carried {
            Some(after) => after.next,
            None => self.next(statements, end, after)?,
        };
        let goes_on = end > index + 1 || carried.is_some();
        let branch = stmt.downcast_ref::<IfObj>();
        // The other lanes have nothing to run here. Without the split they are held
        // back; with it the engine learns that they are at the end of the kernel or
        // need the lanes that wait.
        let has_else = branch.is_some_and(|branch| branch.else_case.is_some());
        if !goes_on && (!splits || !has_else && meet == Next::Other) {
            return Ok((index, false));
        }
        let condition = branch.map(|branch| self.emit_condition(branch)).transpose()?;
        let varying = condition
            .as_ref()
            .is_some_and(|condition| condition.uniformity != Uniformity::Uniform);
        if let (Some(branch), Some(condition)) = (branch, &condition) {
            // A varying branch that cannot split has an instruction of the whole warp.
            let apart = if varying { splits } else { ends_split && goes_on };
            if !apart {
                return self.emit_whole_if(statements, index, branch, condition, previous, after);
            }
        }
        let checkpoint = self.partition_checkpoint();
        let line_count = self.lines.len();
        let mut rest = Vec::new();
        let movable = self.movable_binds(&statements[index + 1..end])?;
        for (child, movable) in statements[index + 1..end].iter().zip(movable) {
            if movable {
                self.emit_stmt(child, None)?;
            } else {
                rest.push(child.clone());
            }
        }
        let scope = self.scope_snapshot();
        self.lane_group_depth += usize::from(varying);
        let follow = if rest.is_empty() {
            Ok(carried.cloned())
        } else {
            match self.capture_continuation(&rest, stmt, carried, meet)? {
                Err(reason) if varying => {
                    return unsupported(format!(
                        "lane groups cannot share the statements after a branch: {reason}"
                    ));
                }
                follow => follow.map(Some),
            }
        };
        let result = match (&follow, branch, &condition) {
            (Err(_), ..) => Ok(()),
            (Ok(follow), Some(branch), Some(condition)) if varying => {
                self.emit_lane_groups(branch, condition, follow.as_ref(), meet, previous)
            }
            (Ok(follow), Some(branch), Some(condition)) => {
                self.emit_uniform_if(branch, condition, follow.as_ref(), meet, previous)
            }
            (Ok(follow), ..) => self.emit_then(Some(stmt), follow.as_ref(), meet, previous),
        };
        self.lane_group_depth -= usize::from(varying);
        result?;
        if follow.is_err() {
            // All lanes stay together, as without the split.
            self.restore_partition_checkpoint(&checkpoint);
            self.lines.truncate(line_count);
            return match (branch, &condition) {
                (Some(branch), Some(condition)) => {
                    self.emit_whole_if(statements, index, branch, condition, previous, after)
                }
                _ => Ok((index, false)),
            };
        }
        self.restore_scope(scope);
        Ok((end, carried.is_some()))
    }

    /// Emit the `if` at `index` so that its lanes meet right after it.
    fn emit_whole_if(
        &mut self,
        statements: &[Stmt],
        index: usize,
        branch: &IfObj,
        condition: &RustValue,
        previous: Option<&Stmt>,
        after: Option<&Continuation>,
    ) -> AResult<(usize, bool)> {
        let next = self.next(statements, index + 1, after)?;
        self.with_next(next, |emitter| {
            emitter.emit_if(&statements[index], branch, condition.clone(), previous)
        })?;
        Ok((index + 1, false))
    }

    /// Make one helper of `rest`, the statements after `stmt`, and of `after`, or say
    /// why it cannot be one. Its lanes do `next` then.
    fn capture_continuation(
        &mut self,
        rest: &[Stmt],
        stmt: &Stmt,
        after: Option<&Continuation>,
        next: Next,
    ) -> AResult<Result<Continuation, String>> {
        let outer_levels = std::mem::replace(&mut self.lane_group_levels, self.lane_group_depth);
        let (_, body) = self.capture_split(self.split_arm_depth + 1, true, |emitter| {
            let scope = emitter.scope_snapshot();
            emitter.control_depth += 1;
            let result = emitter.with_next(next, |emitter| {
                emitter.emit_lane_group_sequence(rest, Some(stmt), after)
            });
            emitter.control_depth -= 1;
            emitter.restore_scope(scope);
            result
        })?;
        let levels = self.lane_group_levels - self.lane_group_depth;
        self.lane_group_levels = self.lane_group_levels.max(outer_levels);
        let Some(arguments) = self.split_arguments(&body.effects) else {
            return Ok(Err(body.effects.unsafe_reason.unwrap_or_default()));
        };
        let replacements = &body.effects.variable_replacements;
        let variables: Vec<(String, ObjectRef)> = replacements
            .keys()
            .into_iter()
            .filter_map(|variable| {
                let name = replacements.get(&variable)?.code.clone();
                Some((name, variable))
            })
            .collect();
        let suffix = self.control_name("lane_group");
        let helper = body.into_helper(format!("kernel_{}_{suffix}", self.kernel_index), arguments);
        self.split_helpers.push(helper.clone());
        // A value that a statement computes is computed here, once for every call.
        let codes = self.snapshot_split_call_arguments(&helper);
        for (argument, code) in helper.arguments.iter().zip(codes) {
            let variable = variables.iter().find(|(name, _)| *name == argument.name);
            if let (true, Some((_, variable))) = (argument.snapshot_before_control, variable) {
                let value = self.variables.get(variable).expect("captured variable").clone();
                let value = RustValue { code, requires_statement: false, ..value };
                self.variables.set(variable.clone(), value);
            }
        }
        Ok(Ok(Continuation { helper, variables, next, levels }))
    }

    /// Run `after` with the current lanes. The call may stand in another generated
    /// function than the `if` it follows, so it names the variables as that one does.
    fn emit_continuation(&mut self, after: &Continuation) {
        self.lane_group_levels = self.lane_group_levels.max(self.lane_group_depth + after.levels);
        let mut codes = Vec::new();
        for argument in &after.helper.arguments {
            let variable = after.variables.iter().find(|(name, _)| *name == argument.name);
            codes.push(match variable {
                Some((_, variable)) => {
                    let value = self.lookup_variable(variable).expect("captured variable");
                    let borrow = if argument.rust_type.starts_with('&') { "&" } else { "" };
                    format!("{borrow}{}", value.code)
                }
                None => {
                    self.record_dynamic_buffer_use(&argument.name);
                    argument.call_code.clone()
                }
            });
        }
        self.emit_split_call(&after.helper, Some(codes));
    }

    /// Emit `arm` and then `follow`; without one the lanes of `arm` do `meet` next.
    fn emit_then(
        &mut self,
        arm: Option<&Stmt>,
        follow: Option<&Continuation>,
        meet: Next,
        previous: Option<&Stmt>,
    ) -> AResult<()> {
        let Some(follow) = follow else {
            return arm.map_or(Ok(()), |arm| {
                self.with_next(meet, |emitter| emitter.emit_scoped(arm, previous))
            });
        };
        if let Some(arm) = arm {
            let statements = Self::block(arm);
            if self.splits_until_end(&statements)? {
                self.control_depth += 1;
                let scope = self.scope_snapshot();
                let result = self.emit_lane_group_sequence(&statements, previous, Some(follow));
                self.restore_scope(scope);
                self.control_depth -= 1;
                return result;
            }
            self.with_next(Next::Other, |emitter| emitter.emit_scoped(arm, previous))?;
        }
        self.emit_continuation(follow);
        Ok(())
    }

    /// An `if` that all lanes of the warp decide alike; each side goes on by itself.
    fn emit_uniform_if(
        &mut self,
        branch: &IfObj,
        condition: &RustValue,
        follow: Option<&Continuation>,
        meet: Next,
        previous: Option<&Stmt>,
    ) -> AResult<()> {
        let then_case = Stmt::from(branch.then_case.clone());
        let else_case = branch.else_case.clone().map(Stmt::from);
        self.emit_line(&format!("if {} {{", condition.code));
        self.indent += 1;
        self.emit_then(Some(&then_case), follow, meet, previous)?;
        self.indent -= 1;
        self.emit_line("} else {");
        self.indent += 1;
        self.emit_then(else_case.as_ref(), follow, meet, previous)?;
        self.indent -= 1;
        self.emit_line("}");
        Ok(())
    }

    /// The two groups run `follow` after their side and then do `meet`.
    fn emit_lane_groups(
        &mut self,
        branch: &IfObj,
        condition: &RustValue,
        follow: Option<&Continuation>,
        meet: Next,
        previous: Option<&Stmt>,
    ) -> AResult<()> {
        self.lane_group_levels = self.lane_group_levels.max(self.lane_group_depth);
        let suffix = self.control_name("lanes");
        let parent = format!("parent_context_{suffix}");
        let variant = if condition.control_provenance == ControlProvenance::ElectSync {
            "ElectSync"
        } else {
            "Ordinary"
        };
        let select = |lanes: &str, variant: &str| {
            format!(
                "v2_context_out({})",
                abi::call(
                    "control::branch_context",
                    &[abi::context(&parent), lanes.to_owned()],
                    &[format!("v2::control::{variant}")],
                    true,
                    false,
                )
            )
        };
        self.emit_line(&format!("let {parent} = ctx;"));
        let sides = [
            ("then", "&", Some(Stmt::from(branch.then_case.clone()))),
            ("else", "-", branch.else_case.clone().map(Stmt::from)),
        ];
        for (side, operator, _) in &sides {
            self.emit_line(&format!(
                "let {side}_mask_{suffix} = {parent}.active_mask() {operator} {};",
                condition.code
            ));
        }
        let lanes = format!("[v2_mask(then_mask_{suffix}), v2_mask(else_mask_{suffix})]");
        self.emit_line(&format!(
            "let [mut then_warp_{suffix}, mut else_warp_{suffix}] = {};",
            abi::call(
                "control::fork_lane_groups",
                &[abi::WARP.to_owned(), lanes.clone()],
                &[],
                true,
                false,
            )
        ));
        for (side, _, arm) in sides {
            let mask = format!("{side}_mask_{suffix}");
            self.emit_line(&format!(
                "let {side}_lanes_{suffix} = {}async {{",
                abi::open_call("control::lane_group")
            ));
            self.indent += 1;
            self.emit_line(&format!("let warp = &mut {side}_warp_{suffix};"));
            self.emit_line(&format!("let mut ctx = {};", select(&format!("v2_mask({mask})"), variant)));
            self.emit_line(&format!("if !{mask}.is_empty() {{"));
            self.indent += 1;
            self.emit_then(arm.as_ref(), follow, meet, previous)?;
            self.indent -= 1;
            self.emit_line("}");
            self.emit_line("Ok::<_, EngineError>(v2_mask(ctx.active_mask()))");
            self.indent -= 1;
            self.emit_line("});");
        }
        self.emit_suspend_line(&format!(
            "let end_{suffix} = {};",
            abi::call(
                "control::run_lane_groups",
                &[
                    abi::WARP.to_owned(),
                    lanes.clone(),
                    meet.code(),
                    format!("[then_lanes_{suffix}, else_lanes_{suffix}]"),
                ],
                &[],
                true,
                true,
            )
        ));
        self.emit_line(&format!(
            "{};",
            abi::call(
                "control::join_lane_groups",
                &[
                    abi::WARP.to_owned(),
                    format!("[then_warp_{suffix}, else_warp_{suffix}]"),
                    lanes,
                ],
                &[],
                true,
                false,
            )
        ));
        self.emit_line(&format!(
            "ctx = {};",
            select(&format!("end_{suffix}"), "Ordinary")
        ));
        Ok(())
    }
}
