//! Loops whose condition their body cannot change.
//!
//! Without a `break` or a trap, a lane leaves a `while` only by its condition. If
//! that reads only constants, values bound before the loop and the thread's own
//! variables, and nothing in the body writes one of these variables, then a lane
//! that finds the condition true at the start of a second iteration finds it
//! true forever. Neither the number of iterations nor time is evidence.
//!
//! Every other loop is undecided: one with a `break` or a trap, one that waits for
//! memory, a barrier or a clock, and one whose variables change.

use tvm_tirx::ir::prim::{CastObj, NotObj, SelectObj};
use tvm_tirx::ir::{
    AssertStmtObj, BindObj, BreakObj, CallObj, IntImmObj, TensorLoadObj, TensorRegionObj,
    TensorStoreObj, Var, WhileObj,
};
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::ObjectRefCore;

use super::frontend::KernelPlan;
use super::memory::MemorySpace;
use super::util::{
    as_buffer, as_var, bitwise_expr, dtype_of, ffi_text, node_span, oref, same, span_json, AResult,
    IdSet,
};
use super::{topology_operands, Ctx};
use crate::decode::{call_name, ptx::PtxDecode};

/// The variables that the condition of `stmt` reads, by name and line, if
/// nothing in the body can change its value.
pub fn unchanged_condition(
    ctx: &Ctx,
    plan: &KernelPlan,
    stmt: &WhileObj,
) -> AResult<Option<Vec<String>>> {
    let mut storages = IdSet::default();
    let mut names = Vec::new();
    for node in crate::post_order_nodes(oref(stmt.condition.clone()))?.iter() {
        if let Some(var) = as_var(&node) {
            names.push(name_and_line(plan, &var));
        }
        if let Some(buffer) = as_buffer(&node) {
            if !is_thread_own(plan, &buffer) {
                return Ok(None);
            }
            storages.add(plan.buffer_bindings.storage_key(&buffer)?);
        } else if !is_exact_value(&node)? {
            return Ok(None);
        }
    }
    let changes = |buffers: Vec<Var>| -> AResult<bool> {
        for buffer in &buffers {
            if storages.contains(&plan.buffer_bindings.storage_key(buffer)?) {
                return Ok(true);
            }
        }
        Ok(false)
    };
    for node in crate::post_order_nodes(oref(stmt.body.clone()))?.iter() {
        if can_stop(&node)? || changes(written(ctx, &node)?)? {
            return Ok(None);
        }
    }
    // An address taken anywhere can be written through in the body.
    for node in &plan.nodes {
        if changes(exposed(ctx, node)?)? {
            return Ok(None);
        }
    }
    Ok(Some(names))
}

/// Whether the statement can end the loop, or the whole kernel.
fn can_stop(node: &ObjectRef) -> AResult<bool> {
    Ok(node.downcast_ref::<BreakObj>().is_some()
        || node.downcast_ref::<AssertStmtObj>().is_some()
        || call_name(node)?.as_deref() == Some("tirx.cuda.trap_when_assert_failed"))
}

/// Whether only the thread itself can reach the variable, by its name.
fn is_thread_own(plan: &KernelPlan, buffer: &Var) -> bool {
    let memory = plan.memory_plan.as_ref().expect("memory plan");
    memory.resolve(buffer).is_ok_and(|plan| {
        matches!(plan.space, MemorySpace::Local | MemorySpace::Register)
            && plan.dynamic_data_var.is_none()
    })
}

/// Whether the integer `node` depends on its operands alone. No call does, and
/// the GPU can round a floating-point value differently.
fn is_exact_value(node: &ObjectRef) -> AResult<bool> {
    let known = node.downcast_ref::<IntImmObj>().is_some()
        || as_var(node).is_some()
        || node.downcast_ref::<TensorLoadObj>().is_some()
        || node.downcast_ref::<CastObj>().is_some()
        || node.downcast_ref::<NotObj>().is_some()
        || node.downcast_ref::<SelectObj>().is_some()
        || bitwise_expr(node).is_some()
        || topology_operands(node).is_some();
    if !known {
        return Ok(false);
    }
    let dtype = dtype_of(node)?;
    Ok(["int", "uint", "bool"]
        .iter()
        .any(|kind| dtype.starts_with(kind)))
}

/// The variables that a store or a PTX instruction writes by name.
fn written(ctx: &Ctx, node: &ObjectRef) -> AResult<Vec<Var>> {
    if let Some(store) = node.downcast_ref::<TensorStoreObj>() {
        return Ok(variable(&oref(store.dest.clone())).into_iter().collect());
    }
    let Some(PtxDecode::Decoded(decoded)) = ctx.decoding.ptx_decode(node)? else {
        return Ok(Vec::new());
    };
    let outputs = decoded.operands.iter().filter(|slot| slot.rw.contains('w'));
    Ok(outputs
        .flat_map(|slot| slot.values.iter().flatten())
        .filter_map(variable)
        .collect())
}

/// The variables that a tile operation or a call, other than a PTX instruction,
/// receives: it can take their address or write them.
fn exposed(ctx: &Ctx, node: &ObjectRef) -> AResult<Vec<Var>> {
    if let Some(region) = node.downcast_ref::<TensorRegionObj>() {
        return Ok(variable(&oref(region.source.clone())).into_iter().collect());
    }
    let Some(call) = node.downcast_ref::<CallObj>() else {
        return Ok(Vec::new());
    };
    if let Some(PtxDecode::Decoded(_)) = ctx.decoding.ptx_decode(node)? {
        return Ok(Vec::new());
    }
    Ok(call
        .args
        .iter()
        .map(oref)
        .filter_map(|argument| variable(&argument))
        .collect())
}

/// The variable that `node` is, or is an element of.
fn variable(node: &ObjectRef) -> Option<Var> {
    let element = node.downcast_ref::<TensorLoadObj>();
    as_buffer(&element.map_or_else(|| node.clone(), |load| oref(load.source.clone())))
}

/// All DSL variables can have the same name, so the line tells them apart: that
/// of the kernel, not of a helper it calls.
fn name_and_line(plan: &KernelPlan, var: &Var) -> String {
    let name = ffi_text(&var.name);
    let line = plan.nodes.iter().find_map(|node| {
        node.downcast_ref::<BindObj>()
            .filter(|bind| same(&bind.var, var))?;
        let span = span_json(node_span(node).as_ref())?;
        let outermost = span.get("spans").and_then(|spans| spans.get(0));
        outermost.unwrap_or(&span).get("line")?.as_i64()
    });
    line.map_or_else(
        || format!("`{name}`"),
        |line| format!("`{name}` of line {line}"),
    )
}
