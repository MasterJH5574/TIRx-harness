//! Compile-time tables: the closed tables only the frontend reads, the tables
//! Python shares with it (exported once per process), and the operation
//! registry (`registry.rs`) whose coverage they require.

use crate::analyze::util::json_object;
use std::collections::{HashMap, HashSet};

use tvm_tirx::tvm_ffi::{Any, Array, Map, Result, String as FfiString};

use crate::analyze::util::{ffi_error, Json};
use crate::registry::{self, OpRow};

/// Helpers outside the PTX table that involve other threads than the one that
/// executes them, or whose body is unknown.
const COLLECTIVE_HELPERS: &[&str] = &[
    "tirx.cuda.__shfl_down_sync",
    "tirx.cuda.__shfl_sync",
    "tirx.cuda.__shfl_up_sync",
    "tirx.cuda.__shfl_xor_sync",
    "tirx.cuda.any_sync",
    "tirx.cuda.ballot_sync",
    "tirx.cuda.bmma_sync",
    "tirx.cuda.cluster_sync",
    "tirx.cuda.cta_reduce",
    "tirx.cuda.cta_sync",
    "tirx.cuda.elect_sync",
    "tirx.cuda.func_call",
    "tirx.cuda.grid_sync",
    "tirx.cuda.mma_fill",
    "tirx.cuda.mma_store",
    "tirx.cuda.reduce_add_sync_u32",
    "tirx.cuda.reduce_min_sync_u32",
    "tirx.cuda.syncthreads_and",
    "tirx.cuda.syncthreads_or",
    "tirx.cuda.warp_reduce",
    "tirx.cuda.warp_sync",
    "tirx.cuda.warpgroup_sync",
    "tirx.gpu_storage_sync",
    "tirx.gpu_warp_shuffle",
    "tirx.gpu_warp_shuffle_down",
    "tirx.gpu_warp_shuffle_up",
    "tirx.gpu_warp_shuffle_xor",
    "tirx.ptx_legacy.ldmatrix",
    "tirx.ptx_legacy.mma",
];

/// Operations of one thread that the model does not treat so.
///
/// `cp.async`: Racecheck orders the completion of a copy for the whole warp, so
/// lanes that run apart could hide a race with a copy of another lane.
/// `activemask` returns the lanes that happen to run together, and the engine
/// parks the whole warp in `wait_until`.
fn modeled_for_the_warp(name: &str) -> bool {
    let cp_async = name
        .strip_prefix("tirx.ptx.cp_async_")
        .is_some_and(|rest| !rest.starts_with("bulk"));
    cp_async
        || matches!(
            name,
            "tirx.ptx.activemask"
                | "tirx.cuda.__activemask"
                | "tirx.gpu_warp_activemask"
                | "tirx.cuda.wait_until"
        )
}

/// One registry row as the Python registry export spells it.
fn row_json(ir_name: &str, row: &OpRow, per_thread: bool) -> Json {
    json_object(vec![
        ("ir_name", Json::from(ir_name)),
        ("family", Json::from(row.family)),
        ("support", Json::from(row.support)),
        ("reason", Json::from(row.reason)),
        ("suspends", Json::Bool(row.suspends)),
        ("per_thread", Json::Bool(per_thread)),
    ])
}

#[derive(Default)]
pub struct Schema {
    pub registered_ops: HashMap<String, OpRow>,
    /// PTX operations that involve other threads than the one that executes them:
    /// PTX spells them with `.sync` or `.aligned`, or they are CTA or cluster
    /// barriers.
    pub ptx_collectives: HashSet<String>,
    pub supported_cast_dtypes: HashSet<String>,
    pub supported_buffer_dtypes: HashSet<String>,
    pub supported_parameter_scalar_dtypes: HashSet<String>,
    pub scalar_dtype_bits: HashMap<String, i64>,
    pub serial_loop_annotations: HashSet<String>,
    pub runtime_frontend_node_kinds: HashSet<String>,
    pub compile_only_frontend_node_kinds: HashSet<String>,
    pub integer_binary_node_kinds: HashSet<String>,
    pub register_owner_axes: HashSet<String>,
    pub register_scopes: HashSet<String>,
    pub extractable_vector_dtypes: HashSet<String>,
    /// `dtype_abi.vector_dtype_abis`: dtype -> (element dtype, lanes, element
    /// bits, total bits) for every vector dtype NumSim can store.
    pub vector_dtype_abis: HashMap<String, (String, i64, i64, i64)>,
    pub reinterpret_raw_scalars: HashSet<String>,
    pub reinterpret_identity_scalars: HashSet<String>,
    pub reinterpret_numeric_decode_pairs: HashSet<(String, String)>,
    pub call_scalars: HashSet<String>,
}

fn strings(map: &Map<FfiString, Any>, key: &str) -> Result<Vec<String>> {
    let value = map
        .get(&FfiString::from(key))?
        .ok_or_else(|| ffi_error(&format!("compile schema is missing {key:?}")))?;
    let items = Array::<FfiString>::try_from(value)?;
    Ok(items.iter().map(|item| item.as_str().to_owned()).collect())
}

fn vector_dtype_abis(
    map: &Map<FfiString, Any>,
    key: &str,
) -> Result<HashMap<String, (String, i64, i64, i64)>> {
    let value = map
        .get(&FfiString::from(key))?
        .ok_or_else(|| ffi_error(&format!("compile schema is missing {key:?}")))?;
    let items = Map::<FfiString, Array<Any>>::try_from(value)?;
    let mut abis = HashMap::new();
    for (dtype, abi) in items.iter() {
        let element_dtype = FfiString::try_from(abi.get(0).ok_or_else(|| ffi_error("vector dtype ABI requires four fields"))?)?;
        abis.insert(
            dtype.as_str().to_owned(),
            (
                element_dtype.as_str().to_owned(),
                i64::try_from(abi.get(1).ok_or_else(|| ffi_error("vector dtype ABI requires four fields"))?)?,
                i64::try_from(abi.get(2).ok_or_else(|| ffi_error("vector dtype ABI requires four fields"))?)?,
                i64::try_from(abi.get(3).ok_or_else(|| ffi_error("vector dtype ABI requires four fields"))?)?,
            ),
        );
    }
    Ok(abis)
}

// Closed tables the frontend owns.
const REGISTER_OWNER_AXES: &[&str] = &["laneid", "wid_in_wg", "tid_in_wg"];
const REGISTER_SCOPES: &[&str] = &["local", "local_scalar", "register", "reg"];
const EXTRACTABLE_VECTOR_DTYPES: &[&str] = &[
    "uint32x2",
    "float16x2",
    "bfloat16x2",
    "float32x2",
    "uint64x2",
    "float32x4",
];

const REINTERPRET_NUMERIC_DECODE_PAIRS: &[(&str, &str)] = &[("uint16", "float16")];

const SERIAL_LOOP_ANNOTATIONS: &[&str] = &["tirx.pragma_unroll", "tirx.disable_unroll"];
pub const INTEGER_BINARY_NODE_KINDS: &[&str] = &[
    "Add", "Sub", "Mul", "Div", "Mod", "FloorDiv", "FloorMod", "Min", "Max",
];

/// Runtime node kinds besides the shared `integer_binary_node_kinds`.
const RUNTIME_FRONTEND_NODE_KINDS: &[&str] = &[
    "BitwiseAnd",
    "BitwiseOr",
    "BitwiseXor",
    "BitwiseNot",
    "LShift",
    "RShift",
    "And",
    "AssertStmt",
    "Bind",
    "Break",
    "TensorLoad",
    "BufferStore",
    "Call",
    "Cast",
    "Continue",
    "EQ",
    "Evaluate",
    "FloatImm",
    "For",
    "GE",
    "GT",
    "IfThenElse",
    "IntImm",
    "LE",
    "LT",
    "NE",
    "Not",
    "Or",
    "Return",
    "Select",
    "Shuffle",
    "Var",
    "While",
];
const COMPILE_ONLY_FRONTEND_NODE_KINDS: &[&str] = &[
    "RegionStmt",
    // Operand view; its footprint and effects belong to the consuming tile op.
    "TensorRegion",
    "Ramp",
    "SeqStmt",
    "StringImm",
    // alloc_tensor placement; `decode::tensor_decl` models or rejects it.
    "Tuple",
];

fn owned_set(values: &[&str]) -> HashSet<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

impl Schema {
    pub fn parse(map: &Map<FfiString, Any>) -> Result<Schema> {
        let integer_binary_node_kinds = owned_set(INTEGER_BINARY_NODE_KINDS);
        let ptx_table_names = strings(map, "ptx_table_names")?;
        let mut registered_ops = HashMap::new();
        for row in registry::OPS {
            if registered_ops
                .insert(row.ir_name.to_owned(), *row)
                .is_some()
            {
                return Err(ffi_error(&format!(
                    "duplicate registry operation {:?}",
                    row.ir_name
                )));
            }
        }
        for name in &ptx_table_names {
            if !registered_ops.contains_key(name) {
                return Err(ffi_error(&format!(
                    "target PTX operation {name:?} has no reviewed registry row"
                )));
            }
        }
        Ok(Schema {
            registered_ops,
            ptx_collectives: strings(map, "ptx_collectives")?.into_iter().collect(),
            supported_cast_dtypes: crate::dtypes::with_capability("cast"),
            supported_buffer_dtypes: crate::dtypes::with_capability("buffer"),
            supported_parameter_scalar_dtypes: crate::dtypes::with_capability("scalar"),
            scalar_dtype_bits: crate::dtypes::scalar_bits(),
            serial_loop_annotations: owned_set(SERIAL_LOOP_ANNOTATIONS),
            runtime_frontend_node_kinds: integer_binary_node_kinds
                .iter()
                .cloned()
                .chain(owned_set(RUNTIME_FRONTEND_NODE_KINDS))
                .collect(),
            compile_only_frontend_node_kinds: owned_set(COMPILE_ONLY_FRONTEND_NODE_KINDS),
            integer_binary_node_kinds,
            register_owner_axes: owned_set(REGISTER_OWNER_AXES),
            register_scopes: owned_set(REGISTER_SCOPES),
            extractable_vector_dtypes: owned_set(EXTRACTABLE_VECTOR_DTYPES),
            vector_dtype_abis: vector_dtype_abis(map, "vector_dtype_abis")?,
            reinterpret_raw_scalars: crate::dtypes::with_capability("reinterpret_raw"),
            reinterpret_identity_scalars: crate::dtypes::with_capability("scalar"),
            reinterpret_numeric_decode_pairs: REINTERPRET_NUMERIC_DECODE_PAIRS
                .iter()
                .map(|(source, target)| ((*source).to_owned(), (*target).to_owned()))
                .collect(),
            call_scalars: crate::dtypes::with_capability("scalar"),
        })
    }

    /// Whether each thread executes this operation for itself, whatever the other
    /// lanes of its warp do.
    pub fn acts_per_thread(&self, name: &str) -> bool {
        self.registered_ops.get(name).is_some_and(|row| row.support != "rejected")
            && !self.ptx_collectives.contains(name)
            && !COLLECTIVE_HELPERS.contains(&name)
            && !modeled_for_the_warp(name)
    }

    /// Registry rows in name order, the public helper policy, contextual
    /// paths and tile operation names.
    pub fn registry_json(&self) -> Json {
        let mut names: Vec<&String> = self.registered_ops.keys().collect();
        names.sort();
        json_object(vec![
            (
                "ops",
                Json::Array(
                    names
                        .iter()
                        .map(|name| row_json(name, &self.registered_ops[*name], self.acts_per_thread(name)))
                        .collect(),
                ),
            ),
            (
                "contextual_op_paths",
                Json::Array(
                    registry::CONTEXTUAL_OP_PATHS
                        .iter()
                        .map(|(name, row)| {
                            json_object(vec![
                                ("name", Json::from(*name)),
                                ("op", row_json(row.ir_name, row, self.acts_per_thread(row.ir_name))),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "external_grid_dependency_requirement",
                Json::from(crate::analyze::frontend::EXTERNAL_GRID_DEPENDENCY_REQUIREMENT),
            ),
        ])
    }

    /// `dtype_abi.vector_dtype_abi`: (element dtype, lanes, element bits, total bits).
    pub fn vector_dtype_abi(&self, dtype: &str) -> Option<(String, i64, i64, i64)> {
        self.vector_dtype_abis.get(dtype).cloned()
    }

    pub fn is_supported_buffer_dtype_name(&self, dtype: &str) -> bool {
        self.supported_buffer_dtypes.contains(dtype) || self.vector_dtype_abi(dtype).is_some()
    }

    pub fn call_dtype_bits(&self, dtype: &str) -> Option<i64> {
        crate::tables::dtype_itemsize(self, dtype).map(|itemsize| itemsize * 8)
    }

    /// `(bits, signed)` of an ordinary integer dtype.
    pub fn integer_dtype_bits(&self, dtype: &str) -> Option<(i64, bool)> {
        if !crate::tables::is_integer_dtype(dtype) {
            return None;
        }
        let bits = *self.scalar_dtype_bits.get(dtype)?;
        Some((bits, dtype.starts_with("int")))
    }
}
