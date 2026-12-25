//! Whether a launch that stopped making progress is provably stuck.
//!
//! The simulation can stop although the GPU would run on: it keeps lanes together
//! that PTX lets run apart (PTX ISA, 3.2 Independent Thread Scheduling), and it
//! does not model every way in which a wait can end. So "stuck" is proven only if
//! nothing is left that could act. Every lane of every warp that has not ended
//! either waits in an instruction that only another thread can release, or stands
//! before an instruction that all lanes of its warp run together while one of them
//! waits like that; no asynchronous work is pending, and the whole launch ran.
//! The proof is about the order in which the simulation ran the threads.

use crate::{AwaitedOperation, BlockedOperation, WarpMask};

/// What the executor knows about a stopped launch besides its waits.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StoppedLaunch {
    /// Some warp has run to its end.
    pub(crate) some_warp_ended: bool,
    /// Some warp of the launch never started or was not selected.
    pub(crate) some_warp_missing: bool,
    /// Asynchronous work that has not completed.
    pub(crate) pending: Option<&'static str>,
}

/// Why the launch is not provably stuck, or `None` if it is.
pub(crate) fn unproven_reason(
    blocked_warps: &[usize],
    blocked: &[BlockedOperation],
    launch: StoppedLaunch,
) -> Option<String> {
    let some_thread_ended = launch.some_warp_ended
        || blocked
            .iter()
            .any(|wait| wait.awaited_operation() == AwaitedOperation::LaneGroupKernelEnd);
    for &warp_id in blocked_warps {
        let (mut accounted, mut launched) = (WarpMask::EMPTY, None);
        for wait in blocked.iter().filter(|wait| wait.warp_id == warp_id) {
            let awaited = wait.awaited_operation();
            let counts_threads = match awaited {
                AwaitedOperation::PhysicalMbarrierTryWait | AwaitedOperation::LaneGroupKernelEnd => {
                    false
                }
                AwaitedOperation::NamedBarrierSync
                | AwaitedOperation::ClusterBarrierWait
                | AwaitedOperation::Setmaxnreg
                | AwaitedOperation::LaneGroupAllLanes(_) => true,
                AwaitedOperation::LaneGroupJoin => {
                    return Some(format!(
                        "the simulation holds lanes of warp {warp_id} at a point where it runs \
                         all lanes together, and the GPU may run them on"
                    ));
                }
                AwaitedOperation::SetmaxnregPool
                | AwaitedOperation::CollectivePublish
                | AwaitedOperation::CpAsyncWaitGroup
                | AwaitedOperation::CpAsyncWaitGroupRead
                | AwaitedOperation::BulkWaitGroup
                | AwaitedOperation::BulkWaitGroupRead
                | AwaitedOperation::BulkWaitGroupProxyAsync
                | AwaitedOperation::AtomicLinearization
                | AwaitedOperation::SemanticProgress
                | AwaitedOperation::DeclaredWordWait => {
                    return Some(format!(
                        "warp {warp_id} is in {awaited}, which more than the signal of another \
                         thread can end"
                    ));
                }
            };
            if counts_threads && some_thread_ended {
                return Some(format!(
                    "warp {warp_id} is at {awaited} and other threads have ended; the simulation \
                     does not model how ended threads count there"
                ));
            }
            match wait.lanes() {
                Some(lanes) => {
                    accounted = accounted.union(lanes.waiting());
                    launched = Some(lanes.launched());
                }
                // These two need the whole warp; the engine rejects a part of it.
                None if matches!(
                    awaited,
                    AwaitedOperation::ClusterBarrierWait | AwaitedOperation::Setmaxnreg
                ) =>
                {
                    accounted = WarpMask::FULL;
                }
                None => {}
            }
        }
        if accounted.is_empty() {
            return Some(format!("the simulation did not record what warp {warp_id} waits for"));
        }
        if launched.is_some_and(|launched| !launched.difference(accounted).is_empty()) {
            return Some(format!(
                "the simulation holds lanes of warp {warp_id} back that do not wait themselves, \
                 and the GPU may run them on"
            ));
        }
    }
    if launch.some_warp_missing {
        return Some("not every warp of the launch was simulated".to_owned());
    }
    launch.pending.map(|work| format!("{work} has not completed"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OccurrenceKey, ParticipantState, ScopeInstance, WaitingLanes};

    const LAUNCHED: WarpMask = WarpMask::FULL;

    fn wait(warp_id: usize, awaited: AwaitedOperation, lanes: Option<u32>) -> BlockedOperation {
        BlockedOperation::new(
            warp_id,
            awaited,
            OccurrenceKey::new(
                1,
                "test",
                std::iter::empty::<i64>(),
                ScopeInstance::Warp {
                    global_warp_id: warp_id,
                },
            ),
            None,
            ParticipantState::counted([], 1, 0, None, None),
        )
        .with_lanes(lanes.map(|lanes| {
            let lanes = WarpMask::from_bits(lanes);
            WaitingLanes::new(lanes, lanes, LAUNCHED, LAUNCHED)
        }))
    }

    fn reason(blocked: &[BlockedOperation], launch: StoppedLaunch) -> Option<String> {
        let mut warps = blocked.iter().map(|wait| wait.warp_id).collect::<Vec<_>>();
        warps.dedup();
        unproven_reason(&warps, blocked, launch)
    }

    #[test]
    fn a_launch_is_stuck_when_every_lane_waits_for_another_thread() {
        use AwaitedOperation::*;
        let launch = StoppedLaunch::default();
        for blocked in [
            vec![wait(0, PhysicalMbarrierTryWait, Some(u32::MAX))],
            vec![
                wait(0, PhysicalMbarrierTryWait, Some(1)),
                wait(0, PhysicalMbarrierTryWait, Some(!1)),
                wait(1, NamedBarrierSync, Some(u32::MAX)),
                wait(2, ClusterBarrierWait, None),
            ],
            vec![
                wait(0, PhysicalMbarrierTryWait, Some(1)),
                wait(0, LaneGroupAllLanes("cta_sync"), Some(!1)),
            ],
            vec![
                wait(0, PhysicalMbarrierTryWait, Some(1)),
                wait(0, LaneGroupKernelEnd, Some(!1)),
            ],
        ] {
            assert_eq!(reason(&blocked, launch), None);
        }
    }

    #[test]
    fn a_launch_is_not_proven_stuck_while_something_could_act() {
        use AwaitedOperation::*;
        let stuck = || wait(0, PhysicalMbarrierTryWait, Some(u32::MAX));
        let proven = StoppedLaunch::default();
        let cases = [
            (vec![], proven, ""),
            (vec![wait(0, PhysicalMbarrierTryWait, Some(1))], proven, "do not wait themselves"),
            (
                vec![
                    wait(0, PhysicalMbarrierTryWait, Some(1)),
                    wait(0, LaneGroupJoin, Some(!1)),
                ],
                proven,
                "runs all lanes together",
            ),
            (vec![wait(0, SemanticProgress, None)], proven, "engine.semantic_progress"),
            (vec![wait(0, BulkWaitGroup, None)], proven, "wait_group"),
            (vec![stuck(), wait(0, CollectivePublish, None)], proven, "collective.publish"),
            (
                vec![
                    wait(0, NamedBarrierSync, Some(1)),
                    wait(0, LaneGroupKernelEnd, Some(!1)),
                ],
                proven,
                "ended threads",
            ),
            (
                vec![wait(0, ClusterBarrierWait, None)],
                StoppedLaunch {
                    some_warp_ended: true,
                    ..proven
                },
                "ended threads",
            ),
            (
                vec![stuck()],
                StoppedLaunch {
                    some_warp_missing: true,
                    ..proven
                },
                "not every warp",
            ),
            (
                vec![stuck()],
                StoppedLaunch {
                    pending: Some("a copy"),
                    ..proven
                },
                "a copy has not completed",
            ),
        ];
        for (blocked, launch, expected) in cases {
            let reason = if blocked.is_empty() {
                unproven_reason(&[0], &blocked, launch)
            } else {
                reason(&blocked, launch)
            };
            let reason = reason.expect("not proven");
            assert!(reason.contains(expected), "{reason}");
        }
    }
}
