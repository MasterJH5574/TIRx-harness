//! Memory-instruction ABI.
//!
//! This module is intentionally declaration-sized. Concrete specialization
//! bodies live in `runtime/instructions/mem.rs` and are compiled as part of
//! the engine crate.

use super::{Address, Global};

pub use crate::runtime::instructions::mem::{
    atom, check_vector_ld, declared_wait, ld, ldmatrix, red, st, st_bulk, stmatrix, variant,
    AtomVariant, LdVariant, LdmatrixVariant, MemoryType, RedVariant, StBulkVariant, StVariant,
    StmatrixVariant,
};

super::instruction::located_instructions! {
    [crate::runtime::instructions::mem]
    pub fn discard(address: Address<Global>) -> ();
}
