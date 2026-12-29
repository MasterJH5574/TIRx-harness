//! Instruction-owned pointer flow facts consumed by generic root analysis.

use tvm_tirx::ir::{Call, CallObj, Expr, Op, SeqStmt, Type};
use tvm_tirx::tirx::Function;
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::{self, structural_map, Any, WalkOrder};

use super::ptx::DecodedPtx;
use super::{DECL_TENSOR, TENSOR_DATA_PTR};
use crate::analyze::buffers::call_op_name;
use crate::analyze::util::{as_buffer, ffi_error, function_body, oref, same, AResult};
use crate::tvm_compat::TryCast;

pub enum PointerCall {
    Address(ObjectRef),
    Forward(ObjectRef),
    Select(ObjectRef, ObjectRef),
    Opaque,
}

/// Address-taking escapes storage even before call arity is validated.
pub fn address_operand(call: &CallObj) -> AResult<Option<ObjectRef>> {
    Ok(
        if call_op_name(call)?.as_deref() == Some("tirx.address_of") {
            call.args.get(0).map(oref)
        } else {
            None
        },
    )
}

/// Preserve the existing conservative root rules, including arity guards.
/// This classifies provenance only, not instruction validity or execution.
pub fn pointer_call(call: &CallObj) -> AResult<PointerCall> {
    let name = call_op_name(call)?;
    Ok(match name.as_deref() {
        Some("tirx.address_of") if call.args.len() == 1 => {
            PointerCall::Address(oref(call.args.get(0).ok_or_else(|| ffi_error("missing pointer argument 0"))?))
        }
        Some(
            "tirx.reinterpret"
            | "tirx.ptx.addr"
            | "tirx.ptr_byte_offset"
            | "tirx.handle_add_byte_offset"
            | "tirx.cuda.cvta_generic_to_shared"
            | "tirx.cuda.cvta_generic_to_local"
            | "tirx.cuda.smem_addr_from_u64"
            | "tirx.cuda.sm100_mbarrier_addr",
        ) if !call.args.is_empty() => PointerCall::Forward(oref(call.args.get(0).ok_or_else(|| ffi_error("missing pointer argument 0"))?)),
        Some("prim.if_then_else") if call.args.len() == 3 => {
            PointerCall::Select(oref(call.args.get(1).ok_or_else(|| ffi_error("missing pointer argument 1"))?), oref(call.args.get(2).ok_or_else(|| ffi_error("missing pointer argument 2"))?))
        }
        _ => PointerCall::Opaque,
    })
}

/// The pointer and the bytes that a pointer offset adds to it.
pub fn byte_offset_parts(call: &CallObj) -> AResult<Option<(Expr, Expr)>> {
    let name = call_op_name(call)?;
    if !matches!(name.as_deref(), Some("tirx.ptr_byte_offset" | "tirx.handle_add_byte_offset")) {
        return Ok(None);
    }
    Ok(match (call.args.get(0), call.args.get(1)) {
        (Some(pointer), Some(offset)) if call.args.len() == 2 => Some((pointer, offset)),
        _ => None,
    })
}

/// `func` with `tensor.data` in place of a bare `tensor` whose address a pointer
/// call or a view takes, as in `ptr_byte_offset(tensor, n)` and
/// `decl_tensor(tensor)`: both are the same C variable.
pub fn spell_data_pointers(func: Function) -> AResult<Function> {
    let body = oref(function_body(&func)?);
    let spelled: ObjectRef = structural_map(
        body.clone(),
        |call: Call| -> tvm_ffi::Result<Any> {
            let tensor = match pointer_call(&call) {
                Ok(PointerCall::Forward(source)) => as_buffer(&source),
                _ if matches!(call_op_name(&call), Ok(Some(name)) if name == DECL_TENSOR) => {
                    call.args.get(0).and_then(|data| as_buffer(&oref(data)))
                }
                _ => None,
            };
            let Some(tensor) = tensor else {
                return Ok(call.into());
            };
            let mut args: Vec<Expr> = call.args.iter().cloned().collect();
            let data = Op::get(TENSOR_DATA_PTR)?;
            args[0] =
                Call::new(None, data, [tensor], None, Vec::<Type>::new(), call.loc.clone())?.into();
            Ok(Call::from_fields(
                call.loc.clone(),
                call.ty.clone(),
                call.op.clone(),
                args,
                call.attrs.clone(),
                call.ty_args.clone(),
            )
            .into())
        },
        WalkOrder::PostOrder,
    )?
    .try_into()?;
    if same(&spelled, &body) {
        return Ok(func);
    }
    let body = spelled.try_cast::<SeqStmt>()?;
    let params = func.params.iter().cloned().collect::<Vec<_>>();
    Ok(Function::new(params, &body, func.ret_type.clone(), func.attrs.clone(), func.loc.clone()))
}

/// Sources whose pointer roots survive a register write. Other writes keep
/// the pre-existing empty-source result; generic analysis owns the join.
pub fn register_pointer_sources(decoded: &DecodedPtx) -> AResult<Vec<ObjectRef>> {
    Ok(match decoded.op_name.as_str() {
        "tirx.ptx.mov"
            if matches!(decoded.modifier_or_empty("type"), "b64" | "u64")
                && decoded.operand("a")?.len() == 1
                && decoded
                    .operands
                    .iter()
                    .filter(|s| s.kind == "reg" && s.rw.contains('w'))
                    .map(|s| s.values.len())
                    .sum::<usize>()
                    == 1 =>
        {
            decoded.operand("a")?.iter().flatten().cloned().collect()
        }
        "tirx.ptx.selp" if matches!(decoded.modifier_or_empty("type"), "b64" | "u64") => decoded
            .operand("a")?
            .iter()
            .chain(decoded.operand("b")?)
            .flatten()
            .cloned()
            .collect(),
        _ => Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::ptx::PtxOperand;
    use super::*;
    use crate::analyze::util::{int_const, prim_type, same};
    use tvm_tirx::ir::{Call, Expr, Op, Type};

    fn call(name: &str, args: Vec<Expr>) -> Call {
        let ty: Type = prim_type("uint64").unwrap().into();
        Call::new(Some(&ty), Op::get(name).unwrap(), args, None, Vec::<Type>::new(), tvm_tirx::ir::UNKNOWN_LOC)
            .unwrap()
    }

    #[test]
    fn pointer_calls_preserve_sources_arity_and_address_escapes() {
        let a: Expr = int_const("int32", 1).unwrap().into();
        let b: Expr = int_const("int32", 2).unwrap().into();
        let address = call("tirx.address_of", vec![a.clone()]);
        assert!(
            matches!(pointer_call(&address).unwrap(), PointerCall::Address(v) if same(&v, &oref(a.clone())))
        );
        let malformed_address = call("tirx.address_of", vec![a.clone(), b.clone()]);
        assert!(matches!(
            pointer_call(&malformed_address).unwrap(),
            PointerCall::Opaque
        ));
        assert!(same(
            &address_operand(&malformed_address).unwrap().unwrap(),
            &oref(a.clone())
        ));
        assert!(address_operand(&call("tirx.address_of", vec![]))
            .unwrap()
            .is_none());
        // Python-registered PTX calls are covered by the integration suite.
        for name in ["tirx.reinterpret", "tirx.ptr_byte_offset"] {
            assert!(
                matches!(pointer_call(&call(name, vec![a.clone()])).unwrap(), PointerCall::Forward(v) if same(&v, &oref(a.clone())))
            );
            assert!(matches!(
                pointer_call(&call(name, vec![])).unwrap(),
                PointerCall::Opaque
            ));
        }
        let select = call("prim.if_then_else", vec![a.clone(), a.clone(), b.clone()]);
        assert!(
            matches!(pointer_call(&select).unwrap(), PointerCall::Select(x, y) if same(&x, &oref(a.clone())) && same(&y, &oref(b.clone())))
        );
        assert!(matches!(
            pointer_call(&call("prim.if_then_else", vec![a, b])).unwrap(),
            PointerCall::Opaque
        ));
    }

    fn operand(name: &str, rw: &str, value: ObjectRef) -> PtxOperand {
        PtxOperand {
            name: name.into(),
            kind: "reg".into(),
            rw: rw.into(),
            lanes: 1,
            allow_imm_offset: false,
            operand_type: "b64".into(),
            dtypes: vec!["uint64".into()],
            literal: None,
            values: vec![Some(value)],
        }
    }

    #[test]
    fn register_sources_preserve_width_destination_and_sink_guards() {
        let a = oref(int_const("int32", 1).unwrap());
        let b = oref(int_const("int32", 2).unwrap());
        let mut decoded = DecodedPtx {
            op_name: "tirx.ptx.mov".into(),
            operands: vec![operand("d", "w", b.clone()), operand("a", "r", a.clone())],
            modifiers: vec![("type".into(), "b64".into())],
            predicate: None,
            preserve_dst: false,
            result_type: String::new(),
        };
        for width in ["b64", "u64"] {
            decoded.modifiers[0].1 = width.into();
            let sources = register_pointer_sources(&decoded).unwrap();
            assert_eq!(sources.len(), 1);
            assert!(same(&sources[0], &a));
        }
        decoded.modifiers[0].1 = "b32".into();
        assert!(register_pointer_sources(&decoded).unwrap().is_empty());
        decoded.modifiers[0].1 = "b64".into();
        decoded.operands[0].values.push(Some(b.clone()));
        assert!(register_pointer_sources(&decoded).unwrap().is_empty());
        decoded.operands[0].values.pop();
        decoded.operands[1].values[0] = None;
        assert!(register_pointer_sources(&decoded).unwrap().is_empty());
        decoded.operands[1].values[0] = Some(a.clone());
        decoded.op_name = "tirx.ptx.selp".into();
        decoded.operands.push(operand("b", "r", b.clone()));
        let sources = register_pointer_sources(&decoded).unwrap();
        assert_eq!(sources.len(), 2);
        assert!(same(&sources[0], &a) && same(&sources[1], &b));
        decoded.op_name = "tirx.ptx.add".into();
        assert!(register_pointer_sources(&decoded).unwrap().is_empty());
    }
}
