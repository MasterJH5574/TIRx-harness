//! Control-flow and scheduling ABI. Implementations live in `runtime/instructions`.

use super::{Address, Shared};

pub use crate::runtime::instructions::control::{
    branch_context, clc_query_cancel, for_enter, for_exit, fork_lane_groups, griddepcontrol,
    join_lane_groups, lane_group, nanosleep, run_lane_groups, setmaxnreg, variant, while_enter,
    while_exit, BranchVariant, ClcQueryCancelVariant, ElectSync, LaneGroup, LaneGroupsMeet,
    Ordinary, SetmaxnregVariant,
};

super::instruction::located_instructions! {
    [crate::runtime::instructions::control]
    pub async fn clc_try_cancel[const MULTICAST: bool](
        response: Address<Shared>,
        completion_barrier: Address<Shared>,
    ) -> ();
    pub fn trap() -> std::convert::Infallible;
}
