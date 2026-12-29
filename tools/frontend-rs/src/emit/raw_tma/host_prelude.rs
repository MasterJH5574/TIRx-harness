//! Promote canonical host-created TensorMaps to implicit device parameters.

use crate::tvm_compat::TryCast;
use crate::decode::pointers::byte_offset_parts;
use crate::decode::{element_address, projected_buffer, tensor_decl, TensorDecl};
use tvm_tirx::tirx::{TensorMapTypeObj, TensorType};

use std::collections::HashSet;

use crate::analyze::buffers::{call_op_name, BufferBindings};
use crate::analyze::util::{
    as_buffer, buffer_dtype, dtype_of, dtype_text, ffi_error, ffi_text, function_body, int_const,
    int_imm, kind, node_span, oref, prim, same, scalar_bind, span_json, unsupported, AResult,
    Failure, Json,
};
use tvm_tirx::sym::Analyzer;
use tvm_tirx::ir::StringImmObj;
use tvm_tirx::ir::{
    Call,
    CallObj,
    DictAttrs,
    Expr,
    Location,
    Op,
    PtrTypeObj,
    StringImm,
    TensorLoadObj,
    Var,
};
use tvm_tirx::backend::cuda::TensorMapEncodeTiledAttrObj;
use tvm_tirx::ir::{AssertStmtObj, BindObj, EvaluateObj, RegionStmtObj, SeqStmt, SeqStmtObj, Stmt, Type};
use tvm_tirx::tirx::Function;
use crate::analyze::layout::op_binary;
use crate::analyze::topology::{is_launch_entry, LAUNCH_THREAD};
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::{
    Any, Array, DLDataType, DLDataTypeExt, Map, ObjectRefCore, String as FfiString,
};

use super::{implicit_tensor_map_metadata, scalar_parameters, IMPLICIT_TENSOR_MAP_ATTR};

/// The names of the implicit TensorMaps, each at the location of its encode. Only error messages
/// read it. The structural hash ignores a location, so it stays that of the same kernel elsewhere.
const TENSOR_MAP_SOURCES_ATTR: &str = "numsim.tensor_map_sources";

struct Context<'a> {
    func: &'a Function,
    analyzer: Analyzer,
    scalars: Vec<Var>,
    tvm_version: FfiString,
}

impl Context<'_> {
    fn simplify(&self, value: &ObjectRef) -> AResult<Expr> {
        crate::analyze::util::simplify(&self.analyzer, &prim(value)?)
    }

    fn serialize_integer(&self, value: &ObjectRef, field: &str) -> AResult<Json> {
        let value = oref(self.simplify(value)?);
        crate::emit::validate_integer_expression(
            &value,
            &|variable| {
                self.scalars
                    .iter()
                    .any(|parameter| same(variable, parameter))
            },
            &format!("host TensorMap {field}"),
        )?;
        Ok(Json::from(ffi_text(
            &crate::serialization::semantic_ir_json(value, self.tvm_version.clone())?,
        )))
    }

    fn static_int(&self, value: &Expr, field: &str) -> AResult<i64> {
        let simplified = oref(self.simplify(&oref(value.clone()))?);
        match int_imm(&simplified) {
            Some(value) => Ok(value),
            None => unsupported(format!(
                "host TensorMap {field} must be a static integer for NumSim, got {}",
                kind(&simplified).unwrap_or("unknown node")
            )),
        }
    }

    fn enum_value(&self, table: &[Option<&str>], value: &Expr, field: &str) -> AResult<Json> {
        let raw = self.static_int(value, field)?;
        match usize::try_from(raw).ok().and_then(|index| table.get(index)) {
            Some(Some(value)) => Ok(Json::from(*value)),
            Some(None) => Ok(Json::Null),
            None => unsupported(format!(
                "host TensorMap {field} enum value {raw} is not supported by NumSim"
            )),
        }
    }

    fn tensor_map_alloca(&self, statement: &Stmt) -> AResult<Option<Var>> {
        let Some(bind) = statement.downcast_ref::<BindObj>() else {
            return Ok(None);
        };
        let Some(call) = bind.value.downcast_ref::<CallObj>() else {
            return Ok(None);
        };
        if call_op_name(call)?.as_deref() != Some("tirx.stack_alloca")
            || call
                .args
                .get(0)
                .and_then(|value| string_imm(&value))
                .as_deref()
                != Some("tensormap")
        {
            return Ok(None);
        }
        if call.args.len() != 2
            || self.static_int(
                &call.args.get(1).expect("allocation count"),
                "allocation count",
            )? != 1
        {
            return unsupported(
                "NumSim only supports canonical single-descriptor TensorMap stack allocations",
            );
        }
        if !bind
            .var
            .ty
            .downcast_ref::<PtrTypeObj>()
            .is_some_and(|pointer| pointer.element_type.downcast_ref::<TensorMapTypeObj>().is_some())
        {
            return unsupported(
                "host TensorMap allocation must bind a variable with TensorMap type",
            );
        }
        Ok(Some(bind.var.clone()))
    }

    fn base_buffer_and_offset(
        &self,
        bindings: &BufferBindings,
        mut address: Expr,
    ) -> AResult<(String, Json)> {
        let mut offsets: Vec<Expr> = Vec::new();
        let buffer = loop {
            let Some((source, added)) = tensor_address(address)? else {
                return unsupported(
                    "operand data: NumSim supports the address of a kernel argument's data, of \
                     one of its elements, or a byte offset from these",
                );
            };
            offsets.extend(added);
            offsets.extend(bindings.root_byte_offset(&source)?);
            let root = bindings.storage_key(&source)?;
            if let Some(buffer) = as_buffer(&root) {
                break buffer;
            }
            address = root.try_cast()?;
        };
        let mut byte_offset: Expr = int_const("int64", 0)?.into();
        for offset in offsets {
            byte_offset = op_binary("_OpAdd", Any::from(byte_offset), Any::from(offset))?;
        }
        let byte_offset = oref(byte_offset);
        let serialized = self.serialize_integer(&byte_offset, "global address byte offset")?;
        if self
            .func
            .params
            .iter()
            .any(|parameter| same(parameter, &buffer))
        {
            Ok((ffi_text(&buffer.name), serialized))
        } else {
            unsupported(format!(
                "host TensorMap base buffer {:?} is not a PrimFunc parameter",
                ffi_text(&buffer.name)
            ))
        }
    }

    fn parse_encode(
        &self,
        bindings: &BufferBindings,
        call: &Call,
        variable: &Var,
    ) -> AResult<Json> {
        let args: Vec<_> = call.args.iter().collect();
        if args.len() < 4 || !same(args[1], variable) {
            return unsupported(format!(
                "host TensorMap encode does not target allocation {:?}",
                ffi_text(&variable.name)
            ));
        }
        let Some(dtype) = string_imm(&args[2]) else {
            return unsupported("host TensorMap dtype must be a static dtype string");
        };
        let rank = self.static_int(&args[3], "rank")?;
        if !(1..=5).contains(&rank) {
            return unsupported(format!("host TensorMap rank must be in 1..5, got {rank}"));
        }
        let rank = rank as usize;
        let expected = 8 + 4 * rank;
        if args.len() != expected && args.len() != expected + 1 {
            return unsupported(format!(
                "host TensorMap rank-{rank} encode has {} arguments; expected {expected} or {}",
                args.len(),
                expected + 1
            ));
        }
        let mut cursor = 5;
        let mut take = |count: usize, field: &str| -> AResult<Json> {
            let result = (0..count)
                .map(|axis| {
                    self.serialize_integer(
                        &oref(args[cursor + axis].clone()),
                        &format!("{field}[{axis}]"),
                    )
                })
                .collect::<AResult<Vec<_>>>()?;
            cursor += count;
            Ok(Json::Array(result))
        };
        let global_shape = take(rank, "global_shape")?;
        let global_strides = take(rank - 1, "global_strides")?;
        let box_shape = take(rank, "box_shape")?;
        let element_strides = take(rank, "element_strides")?;
        let interleave = self.enum_value(
            &[None, Some("16B"), Some("32B")],
            &args[cursor],
            "interleave",
        )?;
        let swizzle = self.enum_value(
            &[None, Some("32B"), Some("64B"), Some("128B")],
            &args[cursor + 1],
            "swizzle",
        )?;
        let l2_promotion = self.enum_value(
            &[None, Some("64B"), Some("128B"), Some("256B")],
            &args[cursor + 2],
            "l2_promotion",
        )?;
        let fill_mode =
            self.enum_value(&[Some("zero"), Some("nan")], &args[cursor + 3], "fill_mode")?;
        cursor += 4;
        let mut tma_dtype = Json::Null;
        let mut fp4_shared_layout = Json::Null;
        if cursor < args.len() {
            match (self.static_int(&args[cursor], "force_cu_dtype")?, dtype.as_str()) {
                (-1, _) => {},
                (11, "float32") => tma_dtype = Json::from("tf32"),
                (13, "float4_e2m1fn") => fp4_shared_layout = Json::from("align8_packed"),
                (14, "float4_e2m1fn") => fp4_shared_layout = Json::from("align16_padded"),
                _ => return unsupported("host TensorMap force_cu_dtype must be -1, TFLOAT32 (11) for float32, or 16U4_ALIGN8B/ALIGN16B (13/14) for float4_e2m1fn"),
            }
        }
        let (base_buffer, base_byte_offset) =
            self.base_buffer_and_offset(bindings, args[4].clone())?;
        self.check_encode_rules(
            call,
            &base_buffer,
            &dtype,
            rank,
            &args,
            &interleave,
            &swizzle,
            &fp4_shared_layout,
        )?;
        Ok(serde_json::json!({
            "name": ffi_text(&variable.name), "base_buffer": base_buffer,
            "base_byte_offset": base_byte_offset, "dtype": dtype,
            "tma_dtype": tma_dtype, "fp4_shared_layout": fp4_shared_layout,
            "global_shape": global_shape, "global_strides": global_strides,
            "box_shape": box_shape, "element_strides": element_strides,
            "interleave": interleave, "swizzle": swizzle,
            "l2_promotion": l2_promotion, "fill_mode": fill_mode,
        }))
    }

    /// Fail with `Failure::InvalidLaunch` when `cuTensorMapEncodeTiled`
    /// rejects the descriptor, so the host prelude fails before the kernel is
    /// launched. Only the documented rules for a non-interleaved descriptor of
    /// whole-byte elements with a static inner box are checked: the inner box
    /// (`boxDim[0] * elementSize`) must be a multiple of 16 bytes, and with a
    /// swizzle mode it must not exceed the swizzle span (32, 64 or 128 bytes).
    #[allow(clippy::too_many_arguments)]
    fn check_encode_rules(
        &self,
        call: &Call,
        base_buffer: &str,
        dtype: &str,
        rank: usize,
        args: &[&Expr],
        interleave: &Json,
        swizzle: &Json,
        fp4_shared_layout: &Json,
    ) -> AResult<()> {
        if !interleave.is_null() || !fp4_shared_layout.is_null() {
            return Ok(());
        }
        let Ok(element) = DLDataType::try_from_str(dtype) else {
            return Ok(());
        };
        let element_bits = i64::from(element.bits) * i64::from(element.lanes);
        if element_bits <= 0 || element_bits % 8 != 0 {
            return Ok(());
        }
        let inner_box = oref(self.simplify(&oref(args[4 + 2 * rank].clone()))?);
        let Some(inner_box) = int_imm(&inner_box).filter(|value| *value > 0) else {
            return Ok(());
        };
        let inner_bytes = inner_box * element_bits / 8;
        let violation = if inner_bytes % 16 != 0 {
            Some(format!(
                "its inner box is {inner_bytes} bytes (boxDim[0]={inner_box} x {dtype}), \
                 not a multiple of 16 bytes"
            ))
        } else {
            swizzle.as_str().and_then(|mode| {
                let span: i64 = mode.trim_end_matches('B').parse().ok()?;
                (inner_bytes > span).then(|| {
                    format!(
                        "its inner box is {inner_bytes} bytes (boxDim[0]={inner_box} x {dtype}), \
                         exceeding the {span}-byte span of swizzle {mode}"
                    )
                })
            })
        };
        match violation {
            None => Ok(()),
            Some(reason) => Err(Failure::InvalidLaunch {
                message: format!(
                    "TensorMap over {base_buffer}: cuTensorMapEncodeTiled rejects the descriptor \
                     because {reason}; the host encode fails, so the kernel is never launched"
                ),
                span: span_json(node_span(&oref(call.clone())).as_ref()),
            }),
        }
    }
}

/// The tensor `address` points into and the byte offsets from its data that lead
/// there: through pointer offsets and casts, its data or one of its elements.
fn tensor_address(mut address: Expr) -> AResult<Option<(Var, Vec<Expr>)>> {
    let mut offsets = Vec::new();
    while let Some(call) = address.downcast_ref::<CallObj>() {
        let base = if let Some((base, offset)) = byte_offset_parts(call)? {
            offsets.push(offset);
            base
        } else if call_op_name(call)?.as_deref() == Some("tirx.reinterpret") {
            call.args.get(0).ok_or_else(|| ffi_error("missing call argument 0"))?
        } else {
            break;
        };
        address = base;
    }
    if let Some(tensor) = projected_buffer(&oref(address.clone()))? {
        return Ok(Some((tensor, offsets)));
    }
    let element = match element_address(&address)? {
        Some(element) => Some(element),
        None => static_element_address(&oref(address))?,
    };
    Ok(element.map(|(tensor, offset)| {
        offsets.push(offset);
        (tensor, offsets)
    }))
}

/// `element_address` with static indices, for elements that are not whole bytes too.
fn static_element_address(expression: &ObjectRef) -> AResult<Option<(Var, Expr)>> {
    let Some(call) = expression.downcast_ref::<CallObj>() else {
        return Ok(None);
    };
    if call_op_name(call)?.as_deref() != Some("tirx.address_of") || call.args.len() != 1 {
        return Ok(None);
    }
    let element = call.args.get(0).ok_or_else(|| crate::analyze::util::ffi_error("array index out of bounds"))?;
    let Some(load) = element.downcast_ref::<TensorLoadObj>() else {
        return Ok(None);
    };
    let Some(source) = as_buffer(&oref(load.source.clone())) else {
        return Ok(None);
    };
    let tensor = source.ty.clone().try_cast::<TensorType>().map_err(|_| {
        ffi_error("a tensor variable's type is a TensorType")
    })?;
    if !tensor.has_default_layout(None)? {
        return unsupported(format!(
            "host TensorMap global address into {:?} requires its default layout",
            ffi_text(&source.name)
        ));
    }
    let dtype = DLDataType::try_from_str(&buffer_dtype(&source))?;
    let element_bits = i64::from(dtype.bits) * i64::from(dtype.lanes);
    let mut offset = 0;
    for (extent, index) in tensor.shape.iter().zip(load.indices.iter()) {
        let (Some(extent), Some(index)) = (int_imm(&oref(extent)), int_imm(&oref(index))) else {
            return unsupported("host TensorMap global address requires static element indices");
        };
        offset = offset * extent + index;
    }
    if (offset * element_bits) % 8 != 0 {
        return unsupported("host TensorMap global address must be byte aligned");
    }
    Ok(Some((source, int_const("int64", offset * element_bits / 8)?.into())))
}

fn string_imm(value: &Expr) -> Option<String> {
    value
        .downcast_ref::<StringImmObj>()
        .map(|value| ffi_text(&value.value))
}

fn is_device_entry(statement: &Stmt) -> bool {
    statement.downcast_ref::<RegionStmtObj>().is_some_and(|region| {
        is_launch_entry(region) || region.op.name.as_str() == LAUNCH_THREAD
    })
}

fn encode_call(statement: &Stmt) -> AResult<Option<Call>> {
    let Some(evaluate) = statement.downcast_ref::<EvaluateObj>() else {
        return Ok(None);
    };
    let Ok(call) = evaluate.value.clone().try_cast::<Call>() else {
        return Ok(None);
    };
    if call_op_name(&call)?.as_deref() == Some("tirx.cuda.tensormap_encode_tiled") {
        let Some(attrs) = call
            .attrs
            .as_ref()
            .and_then(|attrs| attrs.downcast_ref::<TensorMapEncodeTiledAttrObj>())
        else {
            return unsupported("typed TensorMap encode requires TensorMapEncodeTiledAttr");
        };
        if !(1..=5).contains(&attrs.rank) {
            return unsupported(format!(
                "host TensorMap rank must be in 1..5, got {}",
                attrs.rank
            ));
        }
        let expected = 1 + 4 * attrs.rank as usize;
        if call.args.len() != expected {
            return unsupported(format!(
                "typed host TensorMap rank-{} encode has {} arguments; expected {expected}",
                attrs.rank,
                call.args.len()
            ));
        }
        // Both public spellings use the same descriptor validation and metadata.
        // The typed op stores dtype/rank/modes in attrs instead of packed operands.
        let mut args: Vec<Expr> = vec![
            StringImm::new("runtime.cuTensorMapEncodeTiled", tvm_tirx::ir::UNKNOWN_LOC).into(),
            call.args.get(0).expect("descriptor"),
            StringImm::new(&dtype_text(attrs.descriptor_dtype), tvm_tirx::ir::UNKNOWN_LOC).into(),
            int_const("int32", attrs.rank)?.into(),
        ];
        args.extend(call.args.iter().skip(1).cloned());
        for mode in [
            attrs.interleave,
            attrs.swizzle,
            attrs.l2_promotion,
            attrs.oob_fill,
            attrs.force_cu_dtype,
        ] {
            args.push(int_const("int32", mode)?.into());
        }
        return Ok(Some(Call::new(
            Some(&call.ty),
            Op::get("tirx.call_packed")?,
            args,
            None,
            Vec::<Type>::new(),
            call.loc.clone(),
        )?));
    }
    if call_op_name(&call)?.as_deref() == Some("tirx.call_packed")
        && call
            .args
            .get(0)
            .and_then(|value| string_imm(&value))
            .as_deref()
            == Some("runtime.cuTensorMapEncodeTiled")
    {
        Ok(Some(call))
    } else {
        Ok(None)
    }
}

pub fn normalize(func: Function, tvm_version: FfiString) -> AResult<Function> {
    if func
        .attrs
        .dict
        .get(&FfiString::from(IMPLICIT_TENSOR_MAP_ATTR))?
        .is_some()
    {
        implicit_tensor_map_metadata(&func)?;
        return Ok(func);
    }
    let body = function_body(&func)?;
    let statements: Vec<Stmt> = match body.downcast_ref::<SeqStmtObj>() {
        Some(sequence) => sequence.seq.iter().cloned().collect(),
        None => vec![body],
    };
    let entries: Vec<_> = statements
        .iter()
        .enumerate()
        .filter(|(_, statement)| is_device_entry(statement))
        .map(|(index, _)| index)
        .collect();
    if entries.is_empty() {
        return Ok(func);
    }
    if entries.len() != 1 {
        return unsupported("NumSim requires exactly one top-level tirx.device_entry");
    }
    let entry_index = entries[0];
    if entry_index == 0 {
        return Ok(func);
    }
    let context = Context {
        func: &func,
        analyzer: Analyzer::new(),
        scalars: scalar_parameters(&func),
        tvm_version,
    };
    let classified = statements[..entry_index]
        .iter()
        .map(|statement| {
            Ok((
                context.tensor_map_alloca(statement)?,
                encode_call(statement)?,
            ))
        })
        .collect::<AResult<Vec<_>>>()?;
    if classified
        .iter()
        .all(|(variable, call)| variable.is_none() && call.is_none())
    {
        return Ok(func);
    }
    if entry_index + 1 != statements.len() {
        return unsupported(
            "NumSim does not support host statements after the top-level tirx.device_entry",
        );
    }
    let mut allocations: Vec<Var> = Vec::new();
    let mut encodes: Vec<Option<(Call, Option<Location>)>> = Vec::new();
    let mut substitutions: Vec<(Var, Expr)> = Vec::new();
    for (statement, (variable, call)) in statements.iter().zip(classified) {
        if let Some(variable) = variable {
            if allocations
                .iter()
                .any(|candidate| same(&variable, candidate))
            {
                return unsupported(format!(
                    "host TensorMap {:?} is allocated more than once",
                    ffi_text(&variable.name)
                ));
            }
            allocations.push(variable);
            encodes.push(None);
            continue;
        }
        let Some(call) = call else {
            let replacements = substitutions.iter().cloned().collect();
            if let Some(assertion) = statement.downcast_ref::<AssertStmtObj>() {
                let condition = crate::substitute(oref(assertion.condition.clone()), replacements)?;
                if int_imm(&oref(context.simplify(&condition)?)).is_none_or(|value| value == 0) {
                    return unsupported(
                        "host assertion before tirx.device_entry must simplify to true",
                    );
                }
            } else if tensor_decl(statement)?.is_some_and(|(_, decl)| matches!(decl, TensorDecl::View(_))) {
                // The complete buffer binding table below keeps these aliases.
            } else if let Some(binding) = scalar_bind(statement) {
                let value = crate::substitute(oref(binding.value.clone()), replacements)?;
                if tensor_address(value.clone().try_cast()?)?.is_some() {
                    substitutions.retain(|(variable, _)| !same(variable, &binding.var));
                    substitutions.push((binding.var.clone(), value.try_cast()?));
                    continue;
                }
                if crate::post_order_nodes(value.clone())?
                    .iter()
                    .any(|node| matches!(kind(&node), Some("Call" | "TensorLoad")))
                {
                    return unsupported(
                        "host scalar binding before tirx.device_entry must be a pure expression",
                    );
                }
                let dtype = dtype_of(&value).unwrap_or_default();
                if !(dtype.starts_with("int") || dtype.starts_with("uint")) {
                    return unsupported(format!("host TensorMap binding {:?} must be an integer expression, got dtype {dtype:?}", ffi_text(&binding.var.name)));
                }
                // Simultaneous substitution uses the last binding for an identity.
                substitutions.retain(|(variable, _)| !same(variable, &binding.var));
                substitutions.push((binding.var.clone(), context.simplify(&value)?.into()));
            } else {
                return unsupported(format!(
                    "unsupported host statement before tirx.device_entry: {}",
                    kind(&oref(statement.clone())).unwrap_or("unknown node")
                ));
            }
            continue;
        };
        let Some(index) = allocations.iter().position(|candidate| {
            call.args
                .get(1)
                .is_some_and(|target| same(&target, candidate))
        }) else {
            return unsupported("host TensorMap encode targets no preceding allocation");
        };
        if encodes[index].is_some() {
            return unsupported(format!(
                "host TensorMap {:?} is encoded more than once",
                ffi_text(&allocations[index].name)
            ));
        }
        // The place that declares the map: TIRx may record it on the statement only.
        let location = [oref(call.clone()), oref(statement.clone())]
            .iter()
            .filter_map(node_span)
            .find(|location| span_json(Some(location)).is_some());
        encodes[index] = Some((call, location));
    }
    if allocations.is_empty() {
        return unsupported(
            "host statements before tirx.device_entry contain no TensorMap allocation",
        );
    }
    let missing: Vec<_> = allocations
        .iter()
        .zip(&encodes)
        .filter(|(_, call)| call.is_none())
        .map(|(variable, _)| ffi_text(&variable.name))
        .collect();
    if !missing.is_empty() {
        return unsupported(format!("host TensorMaps are not encoded: {missing:?}"));
    }
    let bindings = BufferBindings::build(
        &crate::walk_statements(function_body(&func)?)?
            .iter().cloned()
            .collect::<Vec<_>>(),
    )?;
    let substitutions: Map<Var, Expr> = substitutions.into_iter().collect();
    let mut metadata = allocations
        .iter()
        .zip(&encodes)
        .map(|(variable, encode)| {
            let (call, location) = encode.as_ref().expect("encoded allocation");
            let call = crate::substitute(
                oref(call.clone()),
                substitutions.clone(),
            )?
            .try_cast()?;
            context
                .parse_encode(&bindings, &call, variable)
                .map_err(|failure| match failure {
                    Failure::InvalidLaunch {
                        message,
                        span: None,
                    } => Failure::InvalidLaunch {
                        message,
                        span: span_json(location.as_ref()),
                    },
                    Failure::Unsupported { message, .. } => Failure::Unmodeled {
                        target: "call:tirx.cuda.tensormap_encode_tiled".to_owned(),
                        message,
                        span: span_json(location.as_ref()),
                    },
                    failure => failure,
                })
        })
        .collect::<AResult<Vec<_>>>()?;
    let mut used: HashSet<String> = func
        .params
        .iter()
        .map(|parameter| ffi_text(&parameter.name))
        .collect();
    let mut params: Vec<Var> = func.params.iter().cloned().collect();
    let mut renames: Vec<(Var, Expr)> = Vec::new();
    let mut sources: Vec<StringImm> = Vec::new();
    for ((variable, item), encode) in allocations.iter().zip(&mut metadata).zip(encodes) {
        let original = ffi_text(&variable.name);
        let mut name = original.clone();
        if used.contains(&name)
            || allocations
                .iter()
                .filter(|candidate| candidate.name == variable.name)
                .count()
                != 1
        {
            let base = format!("{}_tmap", item["base_buffer"].as_str().expect("base name"));
            name = base.clone();
            let mut suffix = 1;
            while used.contains(&name) {
                name = format!("{base}_{suffix}");
                suffix += 1;
            }
        }
        used.insert(name.clone());
        item["name"] = Json::from(name.clone());
        if let Some(location) = encode.expect("encoded allocation").1 {
            sources.push(StringImm::new(&name, location));
        }
        let normalized = if name == original {
            variable.clone()
        } else {
            let renamed = Var::new(&name, variable.ty.clone(), variable.loc.clone());
            renames.push((variable.clone(), renamed.clone().into()));
            renamed
        };
        params.push(normalized);
    }
    let entry = crate::substitute(
        crate::substitute(oref(statements[entry_index].clone()), substitutions)?,
        renames.into_iter().collect(),
    )?;
    let mut attrs: Vec<(FfiString, Any)> = func.attrs.dict.iter().collect();
    attrs.push((
        FfiString::from(IMPLICIT_TENSOR_MAP_ATTR),
        FfiString::from(Json::Array(metadata).to_string()).into(),
    ));
    attrs.push((
        FfiString::from(TENSOR_MAP_SOURCES_ATTR),
        sources.into_iter().collect::<Array<StringImm>>().into(),
    ));
    let body = SeqStmt::new([entry.try_cast::<Stmt>()?], tvm_tirx::ir::UNKNOWN_LOC);
    Ok(Function::new(
        params,
        &body,
        func.ret_type.clone(),
        DictAttrs::new(attrs.into_iter().collect::<Map<FfiString, Any>>()),
        func.loc.clone(),
    ))
}
