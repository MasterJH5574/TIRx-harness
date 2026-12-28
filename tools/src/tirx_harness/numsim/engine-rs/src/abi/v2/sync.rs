//! Barrier and fence instruction ABI. Implementations live in `runtime/instructions`.

use super::{Address, Shared, R};

pub use crate::runtime::instructions::sync::{
    barrier_cluster_arrive, barrier_cluster_wait, fence, fence_proxy_async, mbarrier_arrive,
    mbarrier_arrive_expect_tx, mbarrier_complete_tx, mbarrier_expect_tx, mbarrier_init,
    mbarrier_test_wait, mbarrier_try_wait, mbarrier_wait_until, tensormap_cp_fenceproxy,
    tensormap_query, tensormap_replace, variant, BarrierClusterArriveVariant,
    BarrierClusterWaitVariant, FenceProxyAsyncVariant, FenceVariant, MbarrierArriveExpectTxVariant,
    MbarrierArriveVariant, MbarrierCompleteTxVariant, MbarrierExpectTxVariant, MbarrierInitVariant,
    MbarrierTestWaitVariant, MbarrierTryWaitVariant, MbarrierWaitUntilVariant,
    TensorMapCopyVariant, TensorMapQueryVariant, TensorMapReplaceVariant,
};

super::instruction::located_instructions! {
    [crate::runtime::instructions::sync]
    pub fn bar_arrive(barrier_id: i64, expected_count: i64) -> ();
    pub async fn bar_sync(barrier_id: i64, expected_count: i64) -> ();
    pub async fn barrier_sync(barrier_id: i64, expected_count: i64) -> ();
    pub fn mbarrier_inval(barrier: Address<Shared>) -> ();
    pub fn mbarrier_check_layout[const LAYOUT: u8](barrier: Address<Shared>) -> R<bool>;
    pub fn mbarrier_pending_count(state: R<u64>) -> R<u32>;
    pub fn fence_mbarrier_init() -> ();
    pub fn fence_alias_read_release() -> ();
}
