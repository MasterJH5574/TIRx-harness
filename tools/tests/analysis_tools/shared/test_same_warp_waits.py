"""One warp whose threads wait and signal in different branches.

PTX ISA 9.5, 3.2 (Independent Thread Scheduling) gives every thread its own
progress and names waiting "for data to be produced by another" thread as a use.
NumSim runs a warp as one task, so a wait inside a branch also holds back the
lanes outside it. A second build runs both sides in turns (test_lane_groups.py).
Where it cannot, the deadlock finding must say which lanes wait and which are held
back, and real deadlocks must stay findings.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tvm_tirx.script import tirx as T

WAIT_A = "T.cuda.mbarrier_wait(a.ptr_to([0]), 0)"
WAIT_B = "T.cuda.mbarrier_wait(b.ptr_to([0]), 0)"
ARRIVE_A = "T.ptx.mbarrier.arrive.shared.b64(a.ptr_to([0]))"
ARRIVE_B = "T.ptx.mbarrier.arrive.shared.b64(b.ptr_to([0]))"
WRITE = "slot[0] = 7"
READ = "output[0] = slot[0]"
# A copy into the slot whose completion and an arrival signal ``a``.
COPY = [
    'T.ptx["cp.async.ca.shared.global"](T.address_of(slot[0]), T.address_of(output[0]), 4)',
    "T.ptx.cp.async_.mbarrier.arrive.shared.b64(a.ptr_to([0]))",
    ARRIVE_A,
]


def _kernel(first: tuple, second: tuple, count: int = 1, later_sync: bool = False):
    """Two threads, each with its own branch: ``(thread, statements)``."""
    branches = "\n".join(
        f"    if tid == {thread}:\n" + "\n".join(f"        {line}" for line in lines)
        for thread, lines in (first, second)
    )
    if later_sync:
        branches += "\n    T.cuda.cta_sync()"
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((1,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    tid = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    slot = T.alloc_shared((1,), "int32")
    a = T.alloc_shared((1,), "uint64")
    b = T.alloc_shared((1,), "uint64")
    if tid == 0:
        T.ptx.mbarrier.init.shared.b64(a.ptr_to([0]), {count})
        T.ptx.mbarrier.init.shared.b64(b.ptr_to([0]), 1)
        slot[0] = -1
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
{branches}
""",
        {"T": T},
    )


def _check(checker, function):
    return checker(function, {"output": np.zeros(1, dtype=np.int32)})


def _blocked(report) -> list[dict]:
    return [
        item
        for finding in report.findings
        for item in finding.details.get("blocked_operations") or []
    ]


@pytest.mark.parametrize("checker", [synccheck, racecheck])
@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param((1, [WRITE, ARRIVE_A]), (0, [WAIT_A, READ]), id="signal_first"),
        pytest.param((0, [WAIT_A, READ]), (32, [WRITE, ARRIVE_A]), id="signal_in_other_warp"),
    ],
)
def test_a_wait_that_is_signalled_is_clean(checker, first, second) -> None:
    assert _check(checker, _kernel(first, second)).verdict == "clean"


@pytest.mark.parametrize(
    "first, second, count",
    [
        pytest.param(
            (0, [WAIT_A, ARRIVE_B]), (32, [WAIT_B, ARRIVE_A]), 1, id="both_wait"
        ),
        pytest.param((0, [WAIT_A]), (32, [ARRIVE_A]), 2, id="wrong_count"),
        pytest.param((0, [WAIT_B]), (32, [ARRIVE_A]), 1, id="wrong_barrier"),
        pytest.param((0, [WAIT_A, ARRIVE_B]), (1, [WAIT_B, ARRIVE_A]), 1, id="same_warp"),
        pytest.param((0, [WAIT_A]), (1, [ARRIVE_A]), 2, id="same_warp_wrong_count"),
    ],
)
@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_real_deadlock_is_still_found(checker, first, second, count) -> None:
    report = _check(checker, _kernel(first, second, count))
    assert [finding.kind for finding in report.findings] == ["deadlock"]
    assert any(item["waiting_lanes"] == [0] for item in _blocked(report))


@pytest.mark.parametrize("later_sync", [False, True])
def test_a_same_warp_wait_names_the_lanes_it_holds_back(later_sync) -> None:
    # The GPU finishes this kernel: thread 1 signals what thread 0 waits for. With the
    # later sync thread 1 does depend on thread 0, but only after it has signalled.
    # The second build leaves a branch with a cp.async whole, so the deadlock stands.
    function = _kernel((0, [WAIT_A, READ]), (1, COPY), later_sync=later_sync)
    report = _check(synccheck, function)
    (blocked,) = (item for item in _blocked(report) if item["waiting_lanes"] == [0])
    assert blocked["held_back_lanes"] == list(range(1, 32))
    text = report.format()
    assert "In each warp lanes 0 wait here" in text
    assert "holds back lanes 1-31 until" in text
    assert "none of them is sent only after this wait has ended" in text


def test_a_wait_of_the_whole_warp_holds_back_no_lane() -> None:
    function = tvm_tirx.script.from_source(
        """@T.function
def kernel(output: T.Tensor((1,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    a = T.alloc_shared((1,), "uint64")
    if T.cuda.lane_id() == 0:
        T.ptx.mbarrier.init.shared.b64(a.ptr_to([0]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    T.cuda.mbarrier_wait(a.ptr_to([0]), 0)
""",
        {"T": T},
    )
    report = _check(synccheck, function)
    assert report.verdict != "clean"
    assert [item["held_back_lanes"] for item in _blocked(report)] == [[]]
    assert "holds back" not in report.format()


def test_lanes_that_reach_one_barrier_on_two_paths_all_wait() -> None:
    # Warp 1 never arrives. Both paths of warp 0 do, and none of its lanes can run on.
    function = tvm_tirx.script.from_source(
        """@T.function
def kernel(output: T.Tensor((1,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    if T.cuda.warp_id() == 0:
        if T.cuda.lane_id() < 8:
            T.ptx.barrier.sync(T.uint32(3), T.uint32(64))
        else:
            T.ptx.barrier.sync(T.uint32(3), T.uint32(64))
""",
        {"T": T},
    )
    report = _check(synccheck, function)
    assert "deadlock" in {finding.kind for finding in report.findings}
    (blocked,) = _blocked(report)
    assert blocked["waiting_lanes"] == list(range(32))
    assert blocked["held_back_lanes"] == []
    assert "holds back" not in report.format()
