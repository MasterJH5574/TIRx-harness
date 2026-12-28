//! Async-copy instruction ABI. Implementations live in `runtime/instructions`.

use super::{Address, Global, R};

pub use crate::runtime::instructions::async_copy::{
    applypriority, cp_async, cp_async_bulk, cp_async_bulk_prefetch_tensor, cp_async_bulk_tensor,
    cp_async_bulk_wait_group, cp_async_mbarrier_arrive, cp_async_wait_group, cp_reduce_async_bulk,
    cp_reduce_async_bulk_tensor, override_tensor_map, prefetch_tensormap, red_async, st_async,
    variant, ApplyPriorityVariant, CpAsyncBulkPrefetchTensorVariant, CpAsyncBulkTensorVariant,
    CpAsyncBulkVariant, CpAsyncBulkWaitGroupVariant, CpAsyncMbarrierArriveVariant, CpAsyncVariant,
    CpAsyncWaitGroupVariant, CpReduceAsyncBulkTensorVariant, CpReduceAsyncBulkVariant,
    RedAsyncVariant, StAsyncVariant,
};

super::instruction::located_instructions! {
    [crate::runtime::instructions::async_copy]
    pub fn prefetch_valid_address(address: Address<Global>) -> ();
    pub fn cp_async_bulk_prefetch(range: (Address<Global>, R<u32>)) -> ();
    pub fn cp_async_commit_group() -> ();
    pub fn cp_async_bulk_commit_group() -> ();
}
