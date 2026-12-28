//! Source-level collective ABI. Implementations live in `runtime/instructions`.

pub use crate::runtime::instructions::collective::{
    bar_reduce, cta_reduce, cta_vote, participate, scope, variant, BarReduceVariant, CtaReduceType,
    CtaReduceVariant,
};

super::instruction::located_instructions! {
    [crate::runtime::instructions::collective]
    pub async fn grid_sync() -> ();
}
