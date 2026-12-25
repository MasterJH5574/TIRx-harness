//! Typed buffer identities and their explicit physical-data bindings.

use crate::tvm_compat::TryCast;
use crate::decode::{data_source, tensor_decl, TensorDecl};
use std::cell::RefCell;
use super::layout::{op_binary, expr_any};
use tvm_tirx::ir::{CallObj, Expr, Op, Stmt, TensorLoadObj, Var, UNKNOWN_LOC};
use tvm_tirx::tvm_ffi::object::ObjectRef;
use tvm_tirx::tvm_ffi::ObjectRefCore;


use super::util::{
    as_buffer, buffer_name, buffer_ref, dtype_text, ffi_text, oref, prim_type, same, unsupported,
    AResult, IdMap, PrimExprExt,
};

/// Name of the op called by a `Call` node, if the callee is an `Op`.
pub fn call_op_name(call: &CallObj) -> AResult<Option<String>> {
    match call.op.clone().try_cast::<Op>() {
        Ok(op) => Ok(Some(ffi_text(&op.name))),
        Err(_) => Ok(None),
    }
}

pub struct BufferBindings {
    /// `(buffer, data)` in declaration order.
    pub declarations: Vec<(Var, Expr)>,
    storage_keys: RefCell<IdMap<ObjectRef>>,
    /// The last declaration of each buffer.
    last: IdMap<usize>,
    /// The offsets of each view that load from memory.
    loaded_offsets: IdMap<Vec<LoadedOffset>>,
}

/// A byte offset of a view declaration that loads from memory. The view keeps
/// the value of its declaration when that memory changes, so `variable` holds
/// it: the declaration binds it, and every address of the view reads it.
#[derive(Clone)]
pub struct LoadedOffset {
    /// Position among the byte offsets of the declared data.
    position: usize,
    pub variable: Var,
    pub value: Expr,
}

impl LoadedOffset {
    fn collect(tensor: &Var, data: &Expr) -> AResult<Vec<Self>> {
        let Some((_, offsets)) = data_source(data)? else {
            return Ok(Vec::new());
        };
        let mut loaded = Vec::new();
        for (position, value) in offsets.into_iter().enumerate() {
            let loads = crate::post_order_nodes(oref(value.clone()))?
                .iter()
                .any(|node| node.downcast_ref::<TensorLoadObj>().is_some());
            if loads {
                let name = format!("{}_start", buffer_name(tensor));
                let ty = prim_type(&dtype_text(value.dtype()))?;
                loaded.push(Self {
                    position,
                    variable: Var::new(&name, ty, UNKNOWN_LOC),
                    value,
                });
            }
        }
        Ok(loaded)
    }
}

impl BufferBindings {
    pub(crate) fn build(statements: &[Stmt]) -> AResult<Self> {
        let mut declarations = Vec::new();
        for statement in statements {
            let Some((tensor, decl)) = tensor_decl(statement)? else {
                continue;
            };
            if let TensorDecl::View(data) = decl {
                declarations.push((tensor, data));
            }
        }
        let mut last = IdMap::default();
        let mut loaded_offsets = IdMap::default();
        for (at, (tensor, data)) in declarations.iter().enumerate() {
            last.set(buffer_ref(tensor), at);
            loaded_offsets.set(buffer_ref(tensor), LoadedOffset::collect(tensor, data)?);
        }
        Ok(Self {
            last,
            loaded_offsets,
            declarations,
            storage_keys: RefCell::new(IdMap::default()),
        })
    }

    /// The last declaration wins.
    pub fn declared_data(&self, buffer: &Var) -> Option<Expr> {
        self.last
            .get(&buffer_ref(buffer))
            .map(|at| self.declarations[*at].1.clone())
    }

    /// The offsets of `view` that its declaration has to evaluate.
    pub fn loaded_offsets(&self, view: &Var) -> &[LoadedOffset] {
        self.loaded_offsets
            .get(&buffer_ref(view))
            .map_or(&[], |loaded| loaded.as_slice())
    }

    /// Typed allocation root (a buffer `Var`) or external pointer expression.
    pub fn storage_key(&self, buffer: &Var) -> AResult<ObjectRef> {
        let mut current = buffer_ref(buffer);
        let mut seen: Vec<ObjectRef> = Vec::new();
        let mut cycle = false;
        while let Some(current_buffer) = as_buffer(&current) {
            if let Some(cached) = self.storage_keys.borrow().get(&current) {
                current = cached.clone();
                break;
            }
            if seen.iter().any(|candidate| same(candidate, &current)) {
                cycle = true;
                break;
            }
            seen.push(current.clone());
            let Some(data) = self.declared_data(&current_buffer) else {
                break;
            };
            match data_source(&data)? {
                Some((source, _)) => current = buffer_ref(&source),
                None => {
                    current = oref(data);
                    break;
                }
            }
        }
        if !cycle {
            let mut cache = self.storage_keys.borrow_mut();
            for candidate in seen {
                cache.insert(candidate, current.clone());
            }
        }
        Ok(current)
    }

    /// The byte offset of `buffer`'s data from its storage root, or `None` at the
    /// root. An offset that loads from memory is the variable its declaration binds.
    pub fn root_byte_offset(&self, buffer: &Var) -> AResult<Option<Expr>> {
        let mut total: Option<Expr> = None;
        let mut current = buffer.clone();
        for _ in 0..=self.declarations.len() {
            let Some(data) = self.declared_data(&current) else {
                return Ok(total);
            };
            let Some((parent, offsets)) = data_source(&data)? else {
                return Ok(total);
            };
            let loaded = self.loaded_offsets(&current);
            for (position, offset) in offsets.into_iter().enumerate() {
                let offset = match loaded.iter().find(|loaded| loaded.position == position) {
                    Some(loaded) => loaded.variable.clone().into(),
                    None => offset,
                };
                total = Some(match total {
                    Some(sum) => op_binary("_OpAdd", expr_any(&sum), expr_any(&offset))?,
                    None => offset,
                });
            }
            current = parent;
        }
        unsupported(format!(
            "buffer:{}:tensor declarations form a cycle",
            buffer_name(buffer)
        ))
    }

    pub fn same_storage(&self, lhs: &Var, rhs: &Var) -> AResult<bool> {
        let left = self.storage_key(lhs)?;
        let right = self.storage_key(rhs)?;
        Ok(same(&left, &right))
    }
}

pub fn same_buffer(bindings: &BufferBindings, lhs: &Var, rhs: &Var) -> AResult<bool> {
    if same(lhs, rhs) {
        return Ok(true);
    }
    bindings.same_storage(lhs, rhs)
}
