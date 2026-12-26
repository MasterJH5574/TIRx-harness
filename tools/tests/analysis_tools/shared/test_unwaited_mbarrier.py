"""Phases of an mbarrier that nobody waits on.

A wait sees only the parity of a phase, so a phase may not be skipped while a
thread can still wait on the barrier. A barrier without any wait or test has no
such thread: a multicast tcgen05.commit, for one, also signals the copy of a
barrier in a block that never looks at it. The checkers know that only at the
end of the run, so a skipped phase is an error as soon as a later wait or test
of any kind reaches the barrier.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tvm_tirx.ir import PtrType
from tvm_tirx.ir.type import PrimType
from tvm_tirx.script import tirx as T

CHECKERS = pytest.mark.parametrize("checker", [synccheck, racecheck])
ARRIVE = "T.ptx.mbarrier.arrive.shared.b64(a.ptr_to([0]))"
EXPECT = "T.ptx.mbarrier.expect_tx.shared.b64(a.ptr_to([0]), 0)"
SYNC = "T.cuda.cta_sync()"
INIT = "T.ptx.mbarrier.init.shared.b64(a.ptr_to([0]), 1)"
INVAL = "T.ptx.mbarrier.inval.shared.b64(a.ptr_to([0]))"


def _wait(phase: int) -> str:
    return f"T.cuda.mbarrier_wait(a.ptr_to([0]), {phase})"


def _test(kind: str, phase: int) -> str:
    ticks = ", T.uint32(1)" if kind == "try_wait" else ""
    return f"T.ptx.mbarrier.{kind}.parity.shared.b64(done[0], a.ptr_to([0]), T.uint32({phase}){ticks})"


def _kernel(*steps, count: int = 1):
    """One block of two warps; a step is a statement of all threads or
    ``(thread, statements)``."""
    body = ""
    for step in steps:
        if isinstance(step, str):
            body += f"    {step}\n"
        else:
            body += f"    if tid == {step[0]}:\n"
            body += "".join(f"        {line}\n" for line in step[1])
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((1,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    tid = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    slot = T.alloc_shared((1,), "int32")
    a = T.alloc_shared((1,), "uint64")
    done = T.alloc_local((1,), "uint32")
    if tid == 0:
        T.ptx.mbarrier.init.shared.b64(a.ptr_to([0]), {count})
        slot[0] = -1
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
{body}""",
        {"T": T},
    )


def _check(checker, function):
    return checker(function, {"output": np.zeros(1, dtype=np.int32)})


def _summary(report):
    return report.verdict, [
        (finding.kind, finding.details.get("effect")) for finding in report.findings
    ]


@CHECKERS
@pytest.mark.parametrize(
    "steps, count",
    [
        pytest.param([(0, [ARRIVE] * 3)], 1, id="one_thread"),
        pytest.param([(0, [ARRIVE] * 3), (32, [ARRIVE] * 3)], 2, id="two_warps"),
        pytest.param([(0, [ARRIVE, EXPECT, ARRIVE])], 1, id="expect_tx"),
        pytest.param(
            [(0, [ARRIVE] * 2), SYNC, (0, [INVAL, INIT]), SYNC, (32, [ARRIVE] * 2)],
            1,
            id="new_lifetime",
        ),
        pytest.param(
            [(0, [ARRIVE] * 2), (32, [ARRIVE] * 2), SYNC, (0, [INVAL])],
            1,
            id="two_warps_invalidated",
        ),
    ],
)
def test_phases_nobody_waits_for_are_clean(checker, steps, count) -> None:
    report = _check(checker, _kernel(*steps, count=count))
    assert _summary(report) == ("clean", []), report.findings


@CHECKERS
@pytest.mark.parametrize(
    "steps, effect",
    [
        pytest.param([(0, [ARRIVE] * 2), SYNC, (32, [_wait(0)])], "arrive", id="wait_phase_0"),
        pytest.param([(0, [ARRIVE] * 2), SYNC, (32, [_wait(1)])], "arrive", id="wait_phase_1"),
        pytest.param([(32, [ARRIVE] * 2), SYNC, (0, [_wait(1)])], "arrive", id="first_warp_waits"),
        pytest.param([(0, [ARRIVE] * 2 + [_wait(1)])], "arrive", id="same_thread"),
        pytest.param([(0, [ARRIVE, EXPECT]), SYNC, (32, [_wait(0)])], "expect_tx", id="expect_tx"),
        # Two completed phases leave parity 1: phase 0 answers false, 1 answers true.
        pytest.param([(0, [ARRIVE] * 2), SYNC, (32, [_test("test_wait", 0)])], "arrive", id="false"),
        pytest.param([(0, [ARRIVE] * 2), SYNC, (32, [_test("test_wait", 1)])], "arrive", id="true"),
        pytest.param([(0, [ARRIVE] * 2), SYNC, (32, [_test("try_wait", 0)])], "arrive", id="try"),
        # Looked at before the skip, with the answer false.
        pytest.param([(32, [_test("test_wait", 0)]), SYNC, (0, [ARRIVE] * 2)], "arrive", id="before"),
        pytest.param(
            [(0, [ARRIVE] * 2), SYNC, (0, [INVAL, INIT]), SYNC, (32, [ARRIVE, _wait(0)])],
            "arrive",
            id="waited_after_reinit",
        ),
    ],
)
def test_a_wait_on_a_barrier_with_a_skipped_phase_is_an_error(checker, steps, effect) -> None:
    report = _check(checker, _kernel(*steps))
    verdict, findings = _summary(report)
    assert verdict == "error"
    kind = (f"mbarrier_{effect}_before_consumption", f"mbarrier.{effect}")
    assert kind in findings, report.findings
    (finding,) = [item for item in report.findings if item.kind == kind[0]]
    assert "before generation 0 was consumed" in finding.message


@CHECKERS
def test_a_waited_barrier_keeps_its_verdict(checker) -> None:
    good = _kernel((0, [ARRIVE, _wait(0), ARRIVE, _wait(1)]))
    assert _summary(_check(checker, good)) == ("clean", [])


def test_a_barrier_without_a_wait_orders_no_data() -> None:
    kernel = _kernel((0, ["slot[0] = 7", ARRIVE, ARRIVE]), (32, ["output[0] = slot[0]"]))
    report = _check(racecheck, kernel)
    assert report.verdict != "clean"
    assert "mbarrier_arrive_before_consumption" not in [item.kind for item in report.findings]


def _two_blocks(waits: str):
    """Block 0 signals the copies of both blocks twice."""
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((1,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=32, cluster=2))
    cta = T.cuda.cluster_cta_id("x")
    lane = T.cuda.lane_id()
    barrier = T.alloc_shared((1,), "uint64")
    bits = T.alloc_local((1,), "uint64")
    T.ptx.mapa.u64(bits[0], barrier.ptr_to([0]), T.uint32(1))
    remote: T.let[
        T.Var(name="remote", ty=PtrType(PrimType("uint64"), "shared"))
    ] = T.reinterpret(bits[0], ty=PtrType(PrimType("uint64"), "shared"))
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(barrier.ptr_to([0]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cluster_sync()
    if (cta == 0) and (lane == 0):
        for phase in T.serial(2):
            T.ptx.mbarrier.arrive.expect_tx.shared__cluster.b64(remote, 0)
            T.ptx.mbarrier.arrive.shared.b64(barrier.ptr_to([0]))
            T.cuda.mbarrier_wait(barrier.ptr_to([0]), phase)
    T.cuda.cluster_sync()
{waits}""",
        {"T": T, "PtrType": PtrType, "PrimType": PrimType},
    )


@CHECKERS
def test_only_the_block_that_waits_needs_its_phases(checker) -> None:
    assert _summary(_check(checker, _two_blocks("    pass\n"))) == ("clean", [])
    late = _two_blocks(
        "    if (cta == 1) and (lane == 0):\n        T.cuda.mbarrier_wait(barrier.ptr_to([0]), 1)\n"
    )
    verdict, findings = _summary(_check(checker, late))
    assert verdict == "error"
    assert ("mbarrier_arrive_before_consumption", "mbarrier.arrive") in findings
