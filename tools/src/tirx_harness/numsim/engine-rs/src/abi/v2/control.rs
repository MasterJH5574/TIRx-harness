//! Control-flow and scheduling ABI. Implementations live in `runtime/instructions`.

pub use crate::runtime::instructions::control::{
    branch_context, clc_query_cancel, clc_try_cancel, for_enter, for_exit, fork_lane_groups,
    griddepcontrol, join_lane_groups, lane_group, nanosleep, run_lane_groups, setmaxnreg, trap,
    variant, while_enter, while_exit, BranchVariant, ClcQueryCancelVariant, ElectSync, LaneGroup,
    LaneGroupsMeet, Ordinary, SetmaxnregVariant,
};
