"""One warp whose threads wait and signal in different branches.

PTX ISA 9.5, 3.2 (Independent Thread Scheduling) lets the threads of a warp make
progress on their own, so a thread may wait for a signal that another thread of its
warp sends in a later branch. NumSim runs a warp as one task and gets stuck there;
a second build then runs the two sides of the waiting branch in turns. These tests
hold both directions: such kernels are no deadlock, and nothing real gets lost.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tirx_harness.numsim import Engine, transpile
from tvm_tirx.script import tirx as T

WRITE = "slot[0] = 7"
READ = "output[0] = slot[0]"
SYNC = "    T.cuda.cta_sync()\n"


def _wait(barrier: str, phase: int = 0) -> str:
    return f"T.cuda.mbarrier_wait({barrier}.ptr_to([0]), {phase})"


def _arrive(barrier: str) -> str:
    return f"T.ptx.mbarrier.arrive.shared.b64({barrier}.ptr_to([0]))"


def _branch(condition: str, *lines: str, indent: int = 4) -> str:
    pad = " " * indent
    return f"{pad}if {condition}:\n" + "".join(f"{pad}    {line}\n" for line in lines)


def _kernel(body: str, count: int = 1):
    """Barriers ``a`` (``count`` arrivals) and ``b`` (one), a shared slot, two warps."""
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((2,), "int32")):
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
{body}""",
        {"T": T},
    )


def _inputs() -> dict[str, np.ndarray]:
    return {"output": np.zeros(2, dtype=np.int32)}


def _kinds(report) -> set[str]:
    return {finding.kind for finding in report.findings}


WAITER = _branch("tid == 0", _wait("a"), READ)
SIGNALLER = _branch("tid == 1", WRITE, _arrive("a"))
HANDOVER = WAITER + SIGNALLER
# Lane 1 starts a copy into the slot; its completion and the arrival signal ``a``.
COPY = (
    'T.ptx["cp.async.ca.shared.global"](T.address_of(slot[0]), T.address_of(output[1]), 4)',
    "T.ptx.cp.async_.mbarrier.arrive.shared.b64(a.ptr_to([0]))",
    _arrive("a"),
)


def _copy_in_else(waiter: tuple[str, ...], copier: tuple[str, ...]) -> str:
    return (
        _branch("tid == 0", *waiter)
        + "    else:\n"
        + _branch("tid == 1", *COPY, *copier, indent=8)
        + _branch("tid == 32", _arrive("b"))
    )


FINISHES = {
    "later_branch": HANDOVER,
    "sync_after_both": HANDOVER + SYNC,
    "if_else": f"    if tid == 0:\n        {_wait('a')}\n        {READ}\n    else:\n"
    + _branch("tid == 1", WRITE, _arrive("a"), indent=8),
    "nested": "    if tid < 2:\n"
    + _branch("tid == 0", _wait("a"), READ, indent=8)
    + _branch("tid == 1", WRITE, _arrive("a"), indent=8),
    "private_array_in_the_waiting_branch": _branch(
        "tid == 0", _wait("a"), "local = T.alloc_local((2,), 'int32')", "local[0] = slot[0]", "output[0] = local[0]"
    )
    + SIGNALLER,
    "private_array_in_the_signalling_branch": WAITER
    + _branch("tid == 1", "local = T.alloc_local((2,), 'int32')", "local[0] = 7", "slot[0] = local[0]", _arrive("a")),
    "two_branches_wait": WAITER
    + _branch("tid == 1", _wait("a"), "output[1] = slot[0]")
    + _branch("tid == 2", WRITE, _arrive("a")),
    "two_branches_wait_for_different_signals": WAITER
    + _branch("tid == 1", _wait("b"), "output[1] = slot[0]")
    + _branch("tid == 2", WRITE, _arrive("b"), _arrive("a")),
    "both_directions": _branch("tid == 0", _wait("a"), READ, _arrive("b"))
    + _branch("tid == 1", WRITE, _arrive("a"), _wait("b"), "slot[0] = 8"),
}


@pytest.mark.parametrize("body", [pytest.param(v, id=k) for k, v in FINISHES.items()])
def test_a_signal_from_the_same_warp_is_no_deadlock(body) -> None:
    function = _kernel(body)
    assert racecheck(function, _inputs()).verdict == "clean"
    # The signals order what matters, so synccheck's proof covers every other order too.
    assert synccheck(function, _inputs()).verdict == "clean"
    result = Engine().run(transpile(function), _inputs())
    assert result.outputs["output"][0] == 7


RACES = {
    "no_wait": _branch("tid == 0", READ) + SIGNALLER,
    "signal_before_the_write": WAITER + _branch("tid == 1", _arrive("a"), WRITE),
    "two_branches_wait_then_write": WAITER
    + _branch("tid == 1", _wait("a"), "slot[0] = 9")
    + _branch("tid == 2", WRITE, _arrive("a")),
    # Lane 0 waits for the other warp's write; that does not cover lane 1.
    "only_the_other_side_waited": _branch("tid == 0", _wait("b"), _wait("a"))
    + _branch("tid == 1", "output[1] = slot[0]", _arrive("a"))
    + _branch("tid == 32", WRITE, _arrive("b")),
    # The signal orders lanes 0 and 1 only.
    "a_third_lane_did_not_wait": HANDOVER + _branch("tid == 2", "output[1] = slot[0]"),
    "read_before_the_wait": _branch("tid == 0", READ, _wait("a")) + SIGNALLER,
}


@pytest.mark.parametrize("body", [pytest.param(v, id=k) for k, v in RACES.items()])
def test_running_in_turns_does_not_order_the_two_sides(body) -> None:
    assert "data_race" in _kinds(racecheck(_kernel(body), _inputs()))


@pytest.mark.parametrize(
    "copier", [(), (_wait("b"), "slot[0] = 9")], ids=["ordered", "races_with_its_own_copy"]
)
def test_a_branch_with_an_async_copy_is_not_split(copier) -> None:
    """The race model orders a copy's completion for the whole warp, which could hide
    the race of the second case, so the deadlock of the first run stands."""

    body = _copy_in_else((_wait("a"),), copier)
    assert _kinds(racecheck(_kernel(body), _inputs())) == {"deadlock"}


def test_an_access_out_of_bounds_behind_the_wait_is_shown() -> None:
    body = _branch("tid == 0", _wait("a"), "output[slot[0]] = 1") + SIGNALLER
    assert "deadlock" not in _kinds(racecheck(_kernel(body), _inputs()))
    assert racecheck(_kernel(body), _inputs()).verdict == "error"


def test_synccheck_does_not_call_an_unproven_order_clean() -> None:
    """Lane 1 may arrive for the second phase before lane 0 has seen the first."""

    body = _branch("tid == 0", _wait("a")) + _branch("tid == 1", _arrive("a"), _arrive("a"))
    report = synccheck(_kernel(body), _inputs())
    assert report.verdict != "clean"


DEADLOCKS = {
    "both_wait": (
        _branch("tid == 0", _wait("a"), _arrive("b")) + _branch("tid == 1", _wait("b"), _arrive("a")),
        1,
    ),
    "both_wait_nested": (
        "    if tid < 2:\n"
        + _branch("tid == 0", _wait("a"), _arrive("b"), indent=8)
        + _branch("tid == 1", _wait("b"), _arrive("a"), indent=8),
        1,
    ),
    "other_warp_waits_too": (
        _branch("tid == 0", _wait("a"), _arrive("b"))
        + _branch("tid == 32", _wait("b"), _arrive("a")),
        1,
    ),
    "wrong_count": (HANDOVER, 2),
    "second_phase_never_comes": (_branch("tid == 0", _wait("a"), _wait("a", 1)) + SIGNALLER, 1),
    "two_branches_wait_for_nothing": (
        WAITER + _branch("tid == 1", _wait("a")) + _branch("tid == 2", WRITE, _arrive("b")),
        1,
    ),
    "wrong_barrier": (_branch("tid == 0", _wait("b"), READ) + SIGNALLER, 1),
    "signal_behind_a_sync": (WAITER + SYNC + SIGNALLER, 1),
}


@pytest.mark.parametrize(
    "body, count", [pytest.param(*value, id=name) for name, value in DEADLOCKS.items()]
)
@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_real_deadlock_stays_a_finding(checker, body, count) -> None:
    assert _kinds(checker(_kernel(body, count), _inputs())) == {"deadlock"}


@pytest.mark.parametrize("checker", [synccheck, racecheck])
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(SIGNALLER + WAITER, id="signal_first"),
        pytest.param(WAITER + _branch("tid == 32", WRITE, _arrive("a")), id="other_warp"),
    ],
)
def test_a_kernel_that_does_not_get_stuck_is_built_once(checker, body, monkeypatch) -> None:
    from tirx_harness.numsim import checker_runner

    monkeypatch.setattr(
        checker_runner, "_has_lane_groups", lambda *_: pytest.fail("a second build was made")
    )
    assert checker(_kernel(body), _inputs()).verdict == "clean"
