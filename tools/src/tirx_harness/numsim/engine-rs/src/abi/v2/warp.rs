//! Warp-scope instruction ABI. Implementations live in `runtime/instructions`.

use super::R;

pub use crate::runtime::instructions::warp::{
    activemask, context, match_sync, movmatrix, redux_sync, shfl_source_mask_bfly,
    shfl_source_mask_down, shfl_source_mask_idx, shfl_source_mask_up, shfl_sync, variant,
    vote_sync, MatchSyncVariant, MovMatrixVariant, ReduxSyncVariant, ShflSyncVariant,
    VoteSyncVariant,
};

super::instruction::located_instructions! {
    [crate::runtime::instructions::warp]
    pub fn elect_sync(member_masks: R<u32>) -> (R<u32>, R<bool>);
    pub async fn bar_warp_sync(member_mask: R<u32>) -> ();
}
