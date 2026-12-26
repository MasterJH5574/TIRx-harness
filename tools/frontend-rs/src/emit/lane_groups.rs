//! Lane groups: the split build of a kernel whose normal run ended in a deadlock.
//!
//! A warp is one task, so a wait inside a branch also stops the lanes outside
//! that branch. PTX schedules the threads of a warp independently (PTX ISA,
//! 3.2 Independent Thread Scheduling): those lanes run on and may send the
//! awaited signal. With `split_lane_groups` set, a varying branch that can wait
//! runs as two parts that take turns: the lanes that take the branch and the
//! lanes that do not. Each part also runs the statements after the branch, up to
//! the first one that does not act for each thread alone (`Schema::acts_per_thread`),
//! that defines a value used later, or that ends the block. There both parts join.
//!
//! A part never executes an instruction of the whole warp, so nothing that must
//! wait for all lanes is passed by some of them. The engine is told what follows
//! the join (`Next`): a part that stands there may be held back by the simulation
//! alone, and then a wait of the other part does not prove a deadlock.

use tvm_tirx::ir::{CallObj, EvaluateObj, IfObj, ReturnObj, Stmt, TensorLoadObj, WhileObj};
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::ObjectRefCore;

use super::super::analyze::util::{oref, scalar_bind, unsupported, AResult, IdSet};
use super::{abi, ControlProvenance, Emitter, RustValue, Uniformity};
use crate::decode::{call_name, projected_buffer, tensor_decl, DECL_TENSOR};

/// Splits inside each other, at most. Every branch of a block that can wait splits
/// the lanes once more; the branches after this many stay whole. The engine numbers
/// at most 62 levels.
const MAX_DEPTH: usize = 48;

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

    /// What follows the first `at` statements of the current block.
    fn next(&self, statements: &[Stmt], at: usize) -> AResult<Next> {
        let Some(stmt) = statements.get(at) else {
            return Ok(self.after_block);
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
        // A definition at the end has no user left in the groups.
        while end > start && self.defined(&statements[end - 1])?.is_some() {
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

    /// The statements of one block, with every branch that can wait split into
    /// lane groups. What lies between two such branches becomes helpers of bounded
    /// size, as in the normal build. The caller owns the scope.
    pub fn emit_lane_group_sequence(
        &mut self,
        statements: &[Stmt],
        previous_sequence_stmt: Option<&Stmt>,
    ) -> AResult<()> {
        let mut previous = previous_sequence_stmt.cloned();
        let mut index = 0;
        while index < statements.len() {
            let mut next = self.emit_lane_group_stmt(statements, index, previous.as_ref())?;
            if next == index {
                // The next branch that may split has to see the statements after it.
                let mut end = index + 1;
                while end < statements.len() && !self.may_split_lane_groups(&statements[end])? {
                    end += 1;
                }
                next += self.with_next(Next::Other, |emitter| {
                    emitter.emit_inner_async_run(&statements[..end], index, previous.as_ref())
                })?;
            }
            if next == index {
                let after = self.next(statements, index + 1)?;
                self.with_next(after, |emitter| {
                    emitter.emit_stmt(&statements[index], previous.as_ref())
                })?;
                next += 1;
            }
            index = next;
            previous = Some(statements[index - 1].clone());
        }
        Ok(())
    }

    /// Emit the branch at `index` and what its lane groups run after it. Returns
    /// the next statement, or `index` when nothing was emitted.
    pub fn emit_lane_group_stmt(
        &mut self,
        statements: &[Stmt],
        index: usize,
        previous: Option<&Stmt>,
    ) -> AResult<usize> {
        let stmt = &statements[index];
        let Some(branch) = stmt.downcast_ref::<IfObj>() else {
            return Ok(index);
        };
        if !self.may_split_lane_groups(stmt)? {
            return Ok(index);
        }
        let mut end = self.lane_group_end(statements, index + 1)?;
        for (at, child) in statements[index + 1..end].iter().enumerate() {
            if self.contains_current_loop_transfer(child)? {
                end = index + 1 + at;
                break;
            }
        }
        let meet = self.next(statements, end)?;
        // The other lanes have nothing to run here. Without the split they are held
        // back; with it the engine learns that they are at the end of the kernel or
        // need the lanes that wait.
        if end == index + 1 && branch.else_case.is_none() && meet == Next::Other {
            return Ok(index);
        }
        let condition = self.emit_condition(branch)?;
        if condition.uniformity == Uniformity::Uniform {
            let after = self.next(statements, index + 1)?;
            self.with_next(after, |emitter| emitter.emit_if(stmt, branch, condition, previous))?;
            return Ok(index + 1);
        }
        let mut rest = Vec::new();
        let movable = self.movable_binds(&statements[index + 1..end])?;
        for (child, movable) in statements[index + 1..end].iter().zip(movable) {
            if movable {
                self.emit_stmt(child, None)?;
            } else {
                rest.push(child.clone());
            }
        }
        self.lane_group_depth += 1;
        let result = self.with_next(meet, |emitter| {
            emitter.emit_lane_groups(stmt, branch, &condition, &rest, previous)
        });
        self.lane_group_depth -= 1;
        result?;
        Ok(end)
    }

    /// `after_block` is where the two groups meet.
    fn emit_lane_groups(
        &mut self,
        stmt: &Stmt,
        branch: &IfObj,
        condition: &RustValue,
        rest: &[Stmt],
        previous: Option<&Stmt>,
    ) -> AResult<()> {
        // Both groups call one helper for the statements after the branch.
        let mut helper = None;
        if !rest.is_empty() {
            let arm_depth = self.split_arm_depth + 1;
            let (_, body) = self.capture_split(arm_depth, true, |emitter| {
                let snapshot = emitter.scope_snapshot();
                emitter.control_depth += 1;
                let result = emitter.emit_lane_group_sequence(rest, Some(stmt));
                emitter.control_depth -= 1;
                emitter.restore_scope(snapshot);
                result
            })?;
            let Some(arguments) = self.split_arguments(&body.effects) else {
                return unsupported(format!(
                    "lane groups cannot share the statements after a branch: {}",
                    body.effects.unsafe_reason.unwrap_or_default()
                ));
            };
            let suffix = self.control_name("lane_group");
            let name = format!("kernel_{}_{suffix}", self.kernel_index);
            let published = body.into_helper(name, arguments);
            self.split_helpers.push(published.clone());
            let codes = self.snapshot_split_call_arguments(&published);
            helper = Some((published, codes));
        }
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
        let meet = self.after_block;
        // The lanes of an arm go on with the statements after the branch.
        let after_arm = if helper.is_some() { Next::Other } else { meet };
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
            if let Some(arm) = arm {
                self.with_next(after_arm, |emitter| emitter.emit_scoped(&arm, previous))?;
            }
            if let Some((helper, codes)) = &helper {
                self.emit_line(&format!("ctx = {};", select("v2_mask(ctx.active_mask())", "Ordinary")));
                self.emit_split_call(helper, Some(codes.clone()));
            }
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
