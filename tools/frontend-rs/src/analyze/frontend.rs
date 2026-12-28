//! `analyze_primfunc` producing the kernel manifest and its source nodes.

use crate::analyze::util::{
    enum_name, function_body, is_tensor_var, json_object, json_strings, tensor_var, TensorVarExt,
};

use tvm_tirx::ir::{
    Expr, FloatImmObj, IntImm, IntImmObj, PrimExpr, PrimType, StringImm, StringImmObj, VarObj,
};
use tvm_tirx::ir::{CallObj, PtrTypeObj, TensorLoadObj, Var};
use tvm_tirx::ir::prim::{Cast, CastObj, RampObj, ShuffleObj};
use tvm_tirx::ir::{
    Evaluate, EvaluateObj, ForObj, IfObj, RegionStmtObj, SeqStmtObj, Stmt, StmtObj, TensorStore,
    TensorStoreObj, WhileObj,
};
use tvm_tirx::tirx::Function;
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::{
    self, structural_map, Any, Array, ObjectRefCore, String as FfiString, WalkOrder,
};

use super::buffers::{call_op_name, BufferBindings};
use super::expression_bindings::ExpressionBindings;
use super::memory::{build_memory_plan, MemoryPlan, MemorySpace};
use super::topology::{extract_topology, validate_for, validate_region, LaunchTopology};
use super::util::{
    as_buffer, buffer_dtype, buffer_name, buffer_scope, dtype_of, dtype_text, ffi_text,
    kind_or_bail, node_span, not_covered, oref, prim_dtype, repr_of, repr_text, runtime_kind,
    sorted_unique, span_json, AResult, Failure, IdSet, Json,
};
use super::vector::{
    classify_contiguous_ramp, classify_vector_buffer_load, classify_vector_extract,
};
use super::Ctx;
use crate::decode::pointers::{pointer_call, PointerCall};
use crate::decode::ptx::PtxDecode;
use crate::emit::raw_tma::TensorMapParameter;

const RAW_TENSOR_MAP_REGISTRY_REQUIREMENT: &str = "raw_tensor_map_registry";
pub use crate::emit::sync::EXTERNAL_GRID_DEPENDENCY_REQUIREMENT;

fn is_supported_buffer_dtype(ctx: &Ctx, buffer: &Var) -> bool {
    let dtype = buffer_dtype(buffer);
    if ctx.schema.is_supported_buffer_dtype_name(&dtype) {
        return true;
    }
    if dtype != "handle" {
        return false;
    }
    let scope = buffer_scope(buffer);
    let shape: Vec<_> = buffer.tensor_type().shape.iter().collect();
    ["local", "local_scalar", "register", "reg"].contains(&scope.as_str())
        && shape.len() == 1
        && super::util::int_imm_expr(&shape[0].clone().into()) == Some(1)
}

/// The characters of a source entry's text; a longer text ends in `...`.
const NODE_TEXT_CHARS: usize = 1000;

/// The operand that stands for an expression which `leading_text` leaves out.
const LEFT_OUT: i64 = 1_987_654_321;

/// The printed text of `node`, exact in the characters a source entry keeps.
///
/// The IR keeps a value that is used many times once, but the printer writes it
/// out at each use. Of a node with many written-out expressions, only the first
/// ones and the first use of every other value are printed: the names, which the
/// printer declares in the order of their first use, stay as in the whole text.
/// Vector values are always printed whole.
pub fn leading_text(node: &ObjectRef) -> AResult<String> {
    let marker = LEFT_OUT.to_string();
    let mut whole = NODE_TEXT_CHARS;
    while let Some(shortened) = without_repeats(node, whole)? {
        let text = repr_text(&shortened)?;
        // The operand starts with its type, well within as many characters.
        if text.find(&marker).is_none_or(|at| at > 2 * NODE_TEXT_CHARS) {
            return Ok(text);
        }
        whole *= 4;
    }
    repr_text(node)
}

/// `node` with every scalar expression after the first `whole` ones left out
/// where the same expression came before; `None` if nothing is left out.
fn without_repeats(node: &ObjectRef, whole: usize) -> AResult<Option<ObjectRef>> {
    let mut repeats = Repeats { whole, seen: IdSet::default(), count: 0, left_out: false };
    let mapped = if let Some(store) = node.downcast_ref::<TensorStoreObj>() {
        // The printer visits the stored value before the indices.
        let value: PrimExpr = repeats.leave_out(oref(store.value.clone()))?.try_into()?;
        // The text starts with the indices: the value must not use up the
        // expressions that are printed whole, or the loop would widen them.
        repeats.count = 0;
        let mut index = |index: PrimExpr| -> AResult<PrimExpr> {
            Ok(repeats.leave_out(oref(index))?.try_into()?)
        };
        let indices = store.indices.iter().map(|value| index(value.clone()));
        let indices = indices.collect::<AResult<Array<PrimExpr>>>()?;
        let loc = tvm_tirx::ir::UNKNOWN_LOC;
        oref(TensorStore::from_fields(loc, store.dest.clone(), indices, value))
    } else {
        repeats.leave_out(node.clone())?.try_into()?
    };
    Ok(repeats.left_out.then_some(mapped))
}

/// The expressions met so far on the way through a node.
struct Repeats {
    whole: usize,
    seen: IdSet,
    count: usize,
    left_out: bool,
}

impl Repeats {
    fn leave_out(&mut self, root: ObjectRef) -> AResult<Any> {
        Ok(structural_map(root, |expr: Expr| self.operand(expr), WalkOrder::PreOrder)?)
    }

    /// `expr`, or the operand that stands for it. That operand is neither a
    /// constant nor an address, so the printer writes the expression around it
    /// as it would with the whole operand.
    fn operand(&mut self, expr: Expr) -> tvm_ffi::Result<Any> {
        self.count += 1;
        let object = oref(expr.clone());
        let scalar = prim_dtype(&expr.ty).filter(|dtype| dtype.lanes == 1);
        if scalar.is_none()
            || !is_compound(&object)
            || is_ptx_address(&object)
            || self.seen.add(object)
            || self.count <= self.whole
        {
            return Ok(expr.into());
        }
        self.left_out = true;
        let value = IntImm::new(PrimType::int(32), LEFT_OUT, tvm_tirx::ir::UNKNOWN_LOC)?;
        let ty = PrimType::try_from(Any::from(expr.ty.clone()))?;
        Ok(Cast::new(ty, value, tvm_tirx::ir::UNKNOWN_LOC)?.into())
    }
}

/// `T.ptx.addr(base, offset)`, which the printer spells by its user.
fn is_ptx_address(expr: &ObjectRef) -> bool {
    expr.downcast_ref::<CallObj>().is_some_and(|call| {
        matches!(call_op_name(call), Ok(Some(name)) if name == "tirx.ptx.addr")
    })
}

/// Whether an expression has operands, so that leaving it out shortens the text.
fn is_compound(expr: &ObjectRef) -> bool {
    expr.downcast_ref::<VarObj>().is_none()
        && expr.downcast_ref::<IntImmObj>().is_none()
        && expr.downcast_ref::<FloatImmObj>().is_none()
        && expr.downcast_ref::<StringImmObj>().is_none()
}

/// A statement header with every child statement rendered as `...`.
fn elided_statement_text(node: &ObjectRef) -> AResult<String> {
    // Child statements have their own source entries.
    let placeholder: Stmt = Evaluate::new(StringImm::new("...", tvm_tirx::ir::UNKNOWN_LOC), tvm_tirx::ir::UNKNOWN_LOC).into();
    let root = node.clone();
    let rendered: ObjectRef = structural_map(
        node.clone(),
        move |stmt: Stmt| -> tvm_ffi::Result<Any> {
            Ok(if super::util::same(&stmt, &root) {
                stmt.into()
            } else {
                placeholder.clone().into()
            })
        },
        WalkOrder::PreOrder,
    )?
    .try_into()?;
    let text = leading_text(&rendered)?.trim().to_owned();
    Ok(if super::util::same(&rendered, node) {
        text
    } else {
        text.replace("T.evaluate(\"...\")", "...")
    })
}

fn node_text(node: &ObjectRef) -> AResult<String> {
    if let Some(seq) = node.downcast_ref::<SeqStmtObj>() {
        return Ok(format!("SeqStmt({} statements)", seq.seq.len()));
    }
    let mut text = if node.downcast_ref::<RegionStmtObj>().is_some()
        || node.downcast_ref::<ForObj>().is_some()
        || node.downcast_ref::<WhileObj>().is_some()
        || node.downcast_ref::<IfObj>().is_some()
    {
        elided_statement_text(node)?
    } else if let Some(text) = crate::emit::pure::source_text(node)? {
        text
    } else {
        leading_text(node)?.trim().to_owned()
    };
    if looks_like_address_printer(&text) {
        let Some(fallback) = call_text(node)? else {
            return not_covered("node text falls back to the address printer");
        };
        text = fallback;
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() > NODE_TEXT_CHARS {
        text = format!("{}...", chars[..NODE_TEXT_CHARS - 3].iter().collect::<String>());
    }
    Ok(text)
}

/// `T.<op>(<operands>)` for a call, or an evaluated call, that the TVMScript
/// printer can only show by address. tvm-tirx's printer recovers a PTX call's
/// surface spelling from its operand count, which two table entries can share
/// (`mbarrier.try_wait.parity` with a report and with a hint); the op is unique.
fn call_text(node: &ObjectRef) -> AResult<Option<String>> {
    let call_node = match node.downcast_ref::<EvaluateObj>() {
        Some(evaluate) => oref(evaluate.value.clone()),
        None => node.clone(),
    };
    let Some(call) = call_node.downcast_ref::<CallObj>() else {
        return Ok(None);
    };
    let Some(op_name) = call_op_name(call)? else {
        return Ok(None);
    };
    let mut operands = Vec::with_capacity(call.args.len());
    for operand in call.args.iter() {
        let text = leading_text(&oref(operand.clone()))?.trim().to_owned();
        if looks_like_address_printer(&text) {
            return Ok(None);
        }
        operands.push(text);
    }
    let name = op_name.strip_prefix("tirx.").unwrap_or(&op_name);
    Ok(Some(format!("T.{name}({})", operands.join(", "))))
}

/// `^[A-Za-z_][A-Za-z0-9_.]*\(0x[0-9A-Fa-f]+\)$`
fn looks_like_address_printer(text: &str) -> bool {
    let Some(open) = text.find('(') else {
        return false;
    };
    let head = &text[..open];
    let tail = &text[open + 1..];
    if head.is_empty() {
        return false;
    }
    let mut chars = head.chars();
    let first = chars.next().unwrap();
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
        return false;
    }
    let Some(inner) = tail.strip_suffix(')') else {
        return false;
    };
    let Some(hex) = inner.strip_prefix("0x") else {
        return false;
    };
    !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit())
}

/// One analyzed kernel: its manifest and the facts emission borrows.
pub struct KernelPlan {
    pub func: Function,
    pub manifest: Json,
    /// Whether the manifest lists no unsupported item.
    pub supported: bool,
    pub statements: Vec<Stmt>,
    pub nodes: Vec<ObjectRef>,
    pub buffer_bindings: BufferBindings,
    pub memory_plan: Option<MemoryPlan>,
    pub expression_bindings: Option<ExpressionBindings>,
    /// The unsupported memory or expression-binding analysis that leaves the kernel
    /// without emission facts.
    pub analysis_failure: Option<(String, Vec<String>)>,
    pub name: String,
    pub topology: LaunchTopology,
    pub buffer_names: Vec<String>,
    pub scalars: Vec<ParameterSpec>,
    pub pointers: Vec<ParameterSpec>,
    pub tensor_maps: Vec<TensorMapParameter>,
    /// The implicit TensorMap metadata attribute of `func`.
    pub implicit_tensor_maps: Vec<Json>,
    pub uses_raw_tensor_map_registry: bool,
    pub requires_implicit_tmem: bool,
    /// Whether any call is a readonly-proxy load.
    pub uses_readonly_proxy: bool,
}

/// A scalar or pointer PrimFunc parameter.
pub struct ParameterSpec {
    pub name: String,
    pub dtype: String,
    pub parameter_index: i64,
}

pub fn analyze_primfunc(ctx: &Ctx, func: &Function) -> AResult<KernelPlan> {
    let statements: Vec<Stmt> = crate::walk_statements(function_body(func)?)?
        .iter()
        .cloned()
        .collect();
    let nodes: Vec<ObjectRef> = crate::post_order_nodes(oref(function_body(func)?))?
        .iter()
        .cloned()
        .collect();
    let buffer_bindings = BufferBindings::build(&statements)?;
    ctx.record_tensor_decls(&buffer_bindings, &nodes)?;
    // A launch CUDA rejects never runs: report it before any coverage gap.
    super::launch_limits::check_launch_limits(ctx, func, &statements, &nodes, &buffer_bindings)?;
    let params: Vec<Var> = func.params.iter().cloned().collect();

    let mut facts = KernelFacts::default();
    let memory =
        build_memory_plan(ctx, func, &statements, &nodes, &buffer_bindings).and_then(|plan| {
            let bindings = ExpressionBindings::build(&ctx.analyzer, &statements, &buffer_bindings)?;
            Ok((plan, bindings))
        });
    let (memory_plan, expression_bindings) = facts.supported_analysis(memory)?.unzip();
    let enclosing_spans = crate::post_order_enclosing_spans(&oref(function_body(func)?))?;
    if enclosing_spans.len() != nodes.len() {
        return Err(Failure::Ffi(crate::analyze::util::ffi_error(
            "enclosing source spans do not align with the source nodes",
        )));
    }
    for (node, enclosing_span) in nodes.iter().zip(&enclosing_spans) {
        facts.record_node(ctx, node, enclosing_span.as_ref())?;
    }
    let tensor_map_facts = crate::emit::raw_tma::scan_tensor_maps(ctx, &nodes, &params)?;
    let uses_raw_tensor_map_registry = tensor_map_facts.uses_registry
        || crate::emit::cuda_helper::requires_tensor_map_registry(&nodes)?;
    let mut semantic_requirements = Vec::new();
    if uses_raw_tensor_map_registry {
        semantic_requirements.push(RAW_TENSOR_MAP_REGISTRY_REQUIREMENT.to_owned());
    }
    if crate::emit::sync::external_grid_dependency(ctx, &nodes)? {
        semantic_requirements.push(EXTERNAL_GRID_DEPENDENCY_REQUIREMENT.to_owned());
    }
    let tmem_requirements = crate::emit::tcgen05::scan_tmem_requirements(&nodes)?;
    let mut unsupported_items = facts.unsupported_node_kinds;
    unsupported_items.extend(facts.semantic_unsupported);
    let (buffers, buffer_names) = buffer_entries(ctx, func, &mut unsupported_items)?;
    let ((scalars, scalar_specs), (pointers, pointer_specs)) =
        scalar_and_pointer_entries(ctx, &params, &mut unsupported_items)?;
    // TMEM is only addressed through raw tcgen05 column operands, so every
    // kernel that uses it addresses one implicit allocation.
    let requires_implicit_tmem = tmem_requirements.uses_tmem && memory_plan.is_some();
    let uses_dynamic_tmem_lifecycle = tmem_requirements.dynamic_lifecycle;
    let uses_readonly_proxy = crate::emit::raw_memory::uses_readonly_proxy(&nodes)?;
    let name = kernel_name(func)?;
    let hash = structural_hash(func)?;
    let topology = extract_topology(ctx, &function_body(func)?, Default::default())?;
    let implicit_tensor_maps = crate::emit::raw_tma::implicit_tensor_map_metadata(func)?;
    let (tensor_maps, tensor_map_parameters) = crate::emit::raw_tma::tensor_map_specs(
        &implicit_tensor_maps,
        &params,
        &tensor_map_facts.parameter_indices,
    );
    let supported = unsupported_items.is_empty();
    let (shared_views, shared_accesses) = match memory_plan.as_ref() {
        Some(plan) => {
            let (tensors, views) = shared_view_entries(plan, &statements, &nodes)?;
            (views, shared_access_entries(ctx, &tensors, &nodes)?)
        }
        None => Default::default(),
    };
    // Source identities and call names live together in the source map.
    let mut manifest_fields = vec![
        ("name", Json::String(name.clone())),
        ("structural_hash", Json::String(hash.to_string())),
        ("topology", topology.json()),
        ("buffers", Json::Array(buffers)),
        ("scalars", Json::Array(scalars)),
        ("pointers", Json::Array(pointers)),
        ("tensor_maps", Json::Array(tensor_maps)),
        ("source_map", Json::Array(facts.source_entries)),
        ("requires_implicit_tmem", Json::Bool(requires_implicit_tmem)),
        (
            "uses_dynamic_tmem_lifecycle",
            Json::Bool(uses_dynamic_tmem_lifecycle),
        ),
        (
            "semantic_requirements",
            json_strings(sorted_unique(semantic_requirements)),
        ),
        ("unsupported", json_strings(unsupported_items)),
    ];
    if !shared_views.is_empty() {
        manifest_fields.push(("shared_views", Json::Array(shared_views)));
    }
    if !shared_accesses.is_empty() {
        manifest_fields.push(("shared_accesses", Json::Array(shared_accesses)));
    }
    let manifest = json_object(manifest_fields);
    let mut plan = KernelPlan {
        func: func.clone(),
        manifest,
        supported,
        statements,
        nodes,
        buffer_bindings,
        memory_plan,
        expression_bindings,
        analysis_failure: facts.analysis_failure,
        name,
        topology,
        buffer_names,
        scalars: scalar_specs,
        pointers: pointer_specs,
        tensor_maps: tensor_map_parameters,
        implicit_tensor_maps,
        uses_raw_tensor_map_registry,
        requires_implicit_tmem,
        uses_readonly_proxy,
    };
    if plan.analysis_failure.is_none() {
        let errors = crate::emit::diagnostics::collect(ctx, &plan)?;
        if let Json::Object(fields) = &mut plan.manifest {
            let unsupported = fields
                .get_mut("unsupported")
                .and_then(Json::as_array_mut)
                .expect("kernel unsupported list");
            for error in errors {
                if !unsupported
                    .iter()
                    .any(|item| item.as_str() == Some(error.as_str()))
                {
                    unsupported.push(Json::String(error));
                }
            }
            plan.supported = unsupported.is_empty();
        }
    }
    Ok(plan)
}

/// `[name, byte offset, byte length, declaring op id]` of every statically
/// placed shared-memory view, at the virtual offsets the generated module gives
/// its shared backings (each aligned to its alignment and at least 16 bytes, in
/// plan order), so a report can name the view nearest to a stray shared address
/// and, through the source map, the kernel line that declares it. The tensors of
/// the views come first, in the same order.
fn shared_view_entries(
    plan: &MemoryPlan,
    statements: &[Stmt],
    nodes: &[ObjectRef],
) -> AResult<(Vec<Var>, Vec<Json>)> {
    let mut declarations: Vec<(Var, Json)> = Vec::new();
    // The first position of each node.
    let mut positions = std::collections::HashMap::new();
    for (at, node) in nodes.iter().enumerate() {
        positions.entry(super::util::ident(node)).or_insert(at);
    }
    for statement in statements {
        if let Some((tensor, _)) = crate::decode::tensor_decl(statement)? {
            let op_id = positions
                .get(&super::util::ident(statement))
                .map_or(Json::Null, |at| Json::from(*at));
            declarations.push((tensor, op_id));
        }
    }
    let mut bases: Vec<(usize, i64)> = Vec::new();
    let mut end = 0_i64;
    for backing in &plan.backings {
        if backing.space != MemorySpace::Shared {
            continue;
        }
        let alignment = 16.max(backing.byte_alignment.unwrap_or(1));
        end = (end + alignment - 1) / alignment * alignment;
        bases.push((backing.index, end));
        end += backing.byte_len.unwrap_or(0);
    }
    Ok(plan
        .buffers
        .iter()
        .filter(|buffer| {
            buffer.space == MemorySpace::Shared
                && buffer.dynamic_data_var.is_none()
                && buffer.layout.dynamic_elem_offset.is_none()
                && buffer.layout.dynamic_layout_elem_offset.is_none()
                && buffer.layout.explicit_strides.is_none()
        })
        .filter_map(|buffer| {
            let base = bases
                .iter()
                .find(|(index, _)| Some(*index) == buffer.backing_index)?
                .1;
            let bytes = buffer.layout.element_count? * buffer.layout.itemsize;
            let op_id = declarations
                .iter()
                .rev()
                .find(|(tensor, _)| super::util::same(tensor, &buffer.buffer))
                .map_or(Json::Null, |(_, op_id)| op_id.clone());
            let entry = Json::Array(vec![
                Json::String(buffer.name.clone()),
                Json::from(base + buffer.layout.elem_offset * buffer.layout.itemsize),
                Json::from(bytes),
                op_id,
            ]);
            Some((buffer.buffer.clone(), entry))
        })
        .unzip())
}

/// `[op id, view position, role]` of every accessed address that is an element
/// of one of `views`. A plain load or store checks its index itself; an access
/// through a pointer can reach another array, and a report needs the indexed one
/// to say so.
fn shared_access_entries(ctx: &Ctx, views: &[Var], nodes: &[ObjectRef]) -> AResult<Vec<Json>> {
    let mut entries = Vec::new();
    if views.is_empty() {
        return Ok(entries);
    }
    let positions: std::collections::HashMap<_, _> = views
        .iter()
        .enumerate()
        .map(|(at, view)| (super::util::ident(view), at))
        .collect();
    for (op_id, node) in nodes.iter().enumerate() {
        for (address, role) in accessed_addresses(ctx, node)? {
            let Some(tensor) = addressed_tensor(address)? else {
                continue;
            };
            if let Some(view) = positions.get(&super::util::ident(&tensor)) {
                entries.push(Json::Array(vec![
                    Json::from(op_id),
                    Json::from(*view),
                    Json::String(role.to_owned()),
                ]));
            }
        }
    }
    Ok(entries)
}

/// The operands of a call whose memory it reads or writes, each with its role:
/// a copy reads its `source` and writes its `destination`; any other access has
/// one `address`. A barrier or a descriptor that a call also takes is neither.
fn accessed_addresses(ctx: &Ctx, node: &ObjectRef) -> AResult<Vec<(ObjectRef, &'static str)>> {
    let Some(call) = node.downcast_ref::<CallObj>() else {
        return Ok(Vec::new());
    };
    if matches!(
        call_op_name(call)?.as_deref(),
        Some("tirx.cuda.atomic_add" | "tirx.cuda.atomic_cas")
    ) {
        let address = call.args.get(0).map(|value| (oref(value), "address"));
        return Ok(address.into_iter().collect());
    }
    let Some(PtxDecode::Decoded(decoded)) = ctx.decoding.ptx_decode(node)? else {
        return Ok(Vec::new());
    };
    let mut addresses = Vec::new();
    for slot in &decoded.operands {
        let role = match (slot.kind.as_str(), slot.name.as_str()) {
            ("addr", "addr" | "p" | "dst") => "address",
            ("addr", "dst_mem") => "destination",
            ("addr", "src_mem") => "source",
            _ => continue,
        };
        for value in slot.values.iter().flatten() {
            addresses.push((value.clone(), role));
        }
    }
    Ok(addresses)
}

/// The tensor whose element address `operand` is, through pointer casts.
fn addressed_tensor(mut operand: ObjectRef) -> AResult<Option<Var>> {
    while let Some(call) = operand.downcast_ref::<CallObj>() {
        operand = match pointer_call(call)? {
            PointerCall::Address(element) => {
                return Ok(element
                    .downcast_ref::<TensorLoadObj>()
                    .and_then(|load| as_buffer(&oref(load.source.clone()))));
            }
            PointerCall::Forward(inner) => inner,
            PointerCall::Select(..) | PointerCall::Opaque => return Ok(None),
        };
    }
    Ok(None)
}

/// What the walk over one kernel's nodes records.
#[derive(Default)]
struct KernelFacts {
    source_entries: Vec<Json>,
    /// `op#<id>:<kind>` for every node kind the frontend does not support.
    unsupported_node_kinds: Vec<String>,
    semantic_unsupported: Vec<String>,
    /// The unsupported memory or expression-binding analysis.
    analysis_failure: Option<(String, Vec<String>)>,
}

impl KernelFacts {
    /// A supported analysis; an unsupported one is recorded and yields `None`.
    fn supported_analysis<T>(&mut self, analysis: AResult<T>) -> AResult<Option<T>> {
        match analysis {
            Ok(analysis) => Ok(Some(analysis)),
            Err(Failure::Unsupported {
                message,
                unsupported,
            }) => {
                self.analysis_failure = Some((message.clone(), unsupported.clone()));
                if unsupported.is_empty() {
                    self.semantic_unsupported.push(message);
                } else {
                    self.semantic_unsupported.extend(unsupported);
                }
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// One node's census, source entry and generic shape/type checks.
    fn record_node(
        &mut self,
        ctx: &Ctx,
        node: &ObjectRef,
        enclosing_span: Option<&Json>,
    ) -> AResult<()> {
        let kind = kind_or_bail(node)?;
        let op_id = self.source_entries.len() as i64;
        if !ctx.schema.runtime_frontend_node_kinds.contains(kind)
            && !ctx.schema.compile_only_frontend_node_kinds.contains(kind)
        {
            self.unsupported_node_kinds
                .push(format!("op#{op_id}:{kind}"));
        }
        self.source_entries.push(source_entry(
            node,
            &runtime_kind(node)?,
            op_id,
            enclosing_span,
        )?);
        check_node(ctx, node, kind, op_id, &mut self.semantic_unsupported)
    }
}

/// The unsupported dtypes and forms of one non-call node.
fn check_node(
    ctx: &Ctx,
    node: &ObjectRef,
    kind: &str,
    op_id: i64,
    unsupported: &mut Vec<String>,
) -> AResult<()> {
    if let Some((name, operands)) = super::util::bitwise_expr(node) {
        for operand in operands {
            let dtype = dtype_of(&operand)?;
            if !crate::tables::is_integer_dtype(&dtype)
                && !(dtype == "bool" && !name.starts_with("shift_"))
            {
                unsupported.push(format!(
                    "op#{op_id}:{kind} requires scalar integer or boolean operands, got {dtype}"
                ));
            }
        }
    }
    if let Some(region) = node.downcast_ref::<RegionStmtObj>() {
        if let Some(error) = validate_region(region)? {
            unsupported.push(format!("op#{op_id}:{error}"));
        }
    }
    if let Some(loop_stmt) = node.downcast_ref::<ForObj>() {
        if let Some(error) = validate_for(ctx, loop_stmt)? {
            unsupported.push(format!("op#{op_id}:{error}"));
        }
    }
    if let Some(store) = node.downcast_ref::<TensorStoreObj>() {
        let buffer = tensor_var(&oref(store.dest.clone()))?;
        if !is_supported_buffer_dtype(ctx, &buffer) {
            unsupported.push(format!(
                "op#{op_id}:BufferStore(dtype={})",
                buffer_dtype(&buffer)
            ));
        }
    }
    if let Some(load) = node.downcast_ref::<TensorLoadObj>() {
        let Some(source) = as_buffer(&oref(load.source.clone())) else {
            return not_covered("TensorLoad source is not a typed buffer");
        };
        if !is_supported_buffer_dtype(ctx, &source) {
            unsupported.push(format!(
                "op#{op_id}:TensorLoad(dtype={})",
                buffer_dtype(&source)
            ));
        }
        if let Err(Failure::Unsupported { message, .. }) =
            classify_vector_buffer_load(ctx, node, load, &source)
        {
            unsupported.push(format!("op#{op_id}:{message}"));
        }
    }
    if let Some(ramp) = node.downcast_ref::<RampObj>() {
        match classify_contiguous_ramp(ctx, node, ramp, None) {
            Ok(_) => {}
            Err(Failure::Unsupported { message, .. }) => {
                unsupported.push(format!("op#{op_id}:{message}"))
            }
            Err(error) => return Err(error),
        }
    }
    if let Some(shuffle) = node.downcast_ref::<ShuffleObj>() {
        match classify_vector_extract(ctx, node, shuffle) {
            Ok(_) => {}
            Err(Failure::Unsupported { message, .. }) => {
                unsupported.push(format!("op#{op_id}:{message}"))
            }
            Err(error) => return Err(error),
        }
    }
    let comparison_kinds = ["LT", "LE", "GT", "GE", "EQ", "NE"];
    if ctx.schema.integer_binary_node_kinds.contains(kind) || comparison_kinds.contains(&kind) {
        let (a, b) = super::topology_operands(node).expect("binary node");
        let mut packed = false;
        for operand in [a, b] {
            let Some(dtype) = prim_dtype(&super::util::expr_type(&operand).expect("typed operand"))
            else {
                return not_covered("binary operand without a primitive type");
            };
            if ctx.schema.vector_dtype_abi(&dtype_text(dtype)).is_some() {
                packed = true;
            }
        }
        if packed {
            unsupported.push(format!(
                "op#{op_id}:{kind} on packed vector storage requires an explicit CUDA/PTX vector operation"
            ));
        }
    }
    if let Some(cast) = node.downcast_ref::<CastObj>() {
        let source_dtype = dtype_of(&oref(cast.value.clone()))?;
        let target_dtype = dtype_of(node)?;
        if !ctx.schema.supported_cast_dtypes.contains(&source_dtype)
            || !ctx.schema.supported_cast_dtypes.contains(&target_dtype)
        {
            unsupported.push(format!("op#{op_id}:Cast({source_dtype}->{target_dtype})"));
        }
    }
    Ok(())
}

/// A resolution failure of `node`: an unmodeled form without a span takes the
/// node's span.
pub(crate) fn with_node_span(failure: Failure, node: &ObjectRef) -> Failure {
    match failure {
        Failure::Unmodeled {
            target,
            message,
            span: None,
        } => Failure::Unmodeled {
            target,
            message,
            span: span_json(node_span(node).as_ref()),
        },
        failure => failure,
    }
}

/// Whether a node without a span of its own takes the span of the nearest
/// enclosing node, the kernel line that wrote it: every operation that a
/// finding can name. An element access or a call used as a value has no span
/// when Python code builds it at trace time.
fn takes_enclosing_span(node: &ObjectRef) -> bool {
    node.downcast_ref::<StmtObj>().is_some()
        || node.downcast_ref::<CallObj>().is_some()
        || node.downcast_ref::<TensorLoadObj>().is_some()
}

/// The `source_map` entry of one node.
fn source_entry(
    node: &ObjectRef,
    kind: &str,
    op_id: i64,
    enclosing_span: Option<&Json>,
) -> AResult<Json> {
    let span = span_json(node_span(node).as_ref()).or_else(|| {
        enclosing_span
            .filter(|_| takes_enclosing_span(node))
            .cloned()
    });
    let mut entry = vec![
        ("op_id", Json::from(op_id)),
        ("kind", Json::from(kind)),
        ("text", Json::String(node_text(node)?)),
        ("span", span.unwrap_or(Json::Null)),
    ];
    if let Some(call) = node.downcast_ref::<CallObj>() {
        if let Some(name) = call_op_name(call)? {
            entry.push((
                "op_name",
                Json::String(crate::decode::canonical_op_name(&name)),
            ));
        }
    }
    Ok(json_object(entry))
}

/// The manifest entries and names of the buffer parameters; unsupported ones
/// are added to `unsupported_items`.
fn buffer_entries(
    ctx: &Ctx,
    func: &Function,
    unsupported_items: &mut Vec<String>,
) -> AResult<(Vec<Json>, Vec<String>)> {
    let mut buffers: Vec<Json> = Vec::new();
    let mut buffer_names: Vec<String> = Vec::new();
    for parameter in crate::buffer_parameters(func.clone())?.iter() {
        let buffer = parameter;
        let buffer_type = buffer.tensor_type();
        let name = buffer_name(&buffer);
        buffer_names.push(name.clone());
        let mut shape_texts = Vec::new();
        for value in buffer_type.shape.iter() {
            shape_texts.push(repr_of(value)?);
        }
        let dtype = buffer_dtype(&buffer);
        let layout = match &buffer_type.layout {
            None => "None".to_owned(),
            Some(layout) => repr_of(layout)?,
        };
        buffers.push(json_object(vec![
            ("parameter", Json::String(name.clone())),
            ("name", Json::String(name.clone())),
            ("shape", json_strings(shape_texts.iter().cloned())),
            ("dtype", Json::String(dtype.clone())),
            ("scope", Json::String(buffer_scope(&buffer))),
            // A TensorType has no element offset; its layout carries any offset.
            ("elem_offset", Json::String("0".to_owned())),
            ("layout", Json::String(layout)),
        ]));
        if !ctx.schema.is_supported_buffer_dtype_name(&dtype) || shape_texts.is_empty() {
            unsupported_items.push(format!(
                "buffer:{name}:requires a supported scalar parameter, got shape={:?}, dtype={dtype}",
                &shape_texts));
        }
    }
    Ok((buffers, buffer_names))
}

/// The manifest entries and specs of the scalar and the pointer parameters;
/// unsupported ones are added to `unsupported_items`.
fn scalar_and_pointer_entries(
    ctx: &Ctx,
    params: &[Var],
    unsupported_items: &mut Vec<String>,
) -> AResult<(
    (Vec<Json>, Vec<ParameterSpec>),
    (Vec<Json>, Vec<ParameterSpec>),
)> {
    let mut scalars: Vec<Json> = Vec::new();
    let mut pointers: Vec<Json> = Vec::new();
    let mut scalar_specs: Vec<ParameterSpec> = Vec::new();
    let mut pointer_specs: Vec<ParameterSpec> = Vec::new();
    for (index, parameter) in params.iter().enumerate() {
        if is_tensor_var(parameter) {
            continue;
        }
        if let Some(pointer) = parameter.ty.downcast_ref::<PtrTypeObj>() {
            let Some(element) = prim_dtype(&pointer.element_type) else {
                continue;
            };
            let dtype = dtype_text(element);
            if dtype.is_empty() || dtype == "handle" {
                continue;
            }
            let name = ffi_text(&parameter.name);
            let storage_scope = enum_name(&*pointer.scope);
            pointers.push(json_object(vec![
                ("name", Json::String(name.clone())),
                ("dtype", Json::String(dtype.clone())),
                ("storage_scope", Json::String(storage_scope.clone())),
                ("parameter_index", Json::from(index as i64)),
            ]));
            pointer_specs.push(ParameterSpec {
                name: name.clone(),
                dtype: dtype.clone(),
                parameter_index: index as i64,
            });
            if !ctx.schema.is_supported_buffer_dtype_name(&dtype) || storage_scope != "global" {
                unsupported_items.push(format!(
                    "pointer:{name}:requires a supported global scalar pointer, got dtype={dtype}, storage_scope={storage_scope}"
                ));
            }
            continue;
        }
        let Some(dtype) = prim_dtype(&parameter.ty) else {
            return not_covered("scalar parameter without a primitive type");
        };
        let dtype = dtype_text(dtype);
        let name = ffi_text(&parameter.name);
        scalars.push(json_object(vec![
            ("name", Json::String(name.clone())),
            ("dtype", Json::String(dtype.clone())),
            ("parameter_index", Json::from(index as i64)),
        ]));
        scalar_specs.push(ParameterSpec {
            name: name.clone(),
            dtype: dtype.clone(),
            parameter_index: index as i64,
        });
        if !ctx
            .schema
            .supported_parameter_scalar_dtypes
            .contains(&dtype)
        {
            unsupported_items.push(format!(
                "scalar:{name}:PrimFunc parameter dtype {dtype} is not supported"
            ));
        }
    }
    Ok(((scalars, scalar_specs), (pointers, pointer_specs)))
}

/// The `global_symbol` attribute, or `main`.
fn kernel_name(func: &Function) -> AResult<String> {
    if let Some(symbol) = func.attrs.dict.get(&FfiString::from("global_symbol"))? {
        if let Ok(text) = FfiString::try_from(symbol) {
            return Ok(ffi_text(&text));
        }
    }
    Ok("main".to_owned())
}

fn structural_hash(func: &Function) -> AResult<u64> {
    let hash: Any = tvm_ffi::cached_global_func!("ffi.StructuralHash").call_tuple((
        Any::from(func.clone()),
        false,
        false,
    ))?;
    // Python renders tvm_ffi.structural_hash as an unsigned 64-bit integer.
    Ok(i64::try_from(hash)? as u64)
}
