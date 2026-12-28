"""One warp whose threads wait and signal in different branches.

PTX ISA 9.5, 3.2 (Independent Thread Scheduling) lets the threads of a warp make
progress on their own, so a thread may wait for a signal that another thread of its
warp sends in a later branch. NumSim runs a warp as one task and gets stuck there;
a second build then runs the two sides of the waiting branch in turns. These tests
hold both directions: such kernels are no deadlock, and nothing real gets lost.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tirx_harness.numsim import Engine, transpile
from tirx_harness.numsim.errors import NumSimExecutionError
from tirx_harness.numsim.transpiler.suspend_scaffold import lane_groups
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


def _kernel(body: str, count: int = 1, block: int = 64, size: int = 4):
    """Barriers ``a`` (``count`` arrivals) and ``b`` (one), shared memory, ``block`` threads."""
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor(({size},), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block={block}))
    tid = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    slot = T.alloc_shared((1,), "int32")
    big = T.alloc_shared((4,), "int32", align=16)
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
    return {"output": np.zeros(4, dtype=np.int32)}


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


# A thread writes ``big`` and starts an asynchronous copy of it to the output.
STORE = (
    *(f"big[{index}] = 7" for index in range(4)),
    "T.ptx.fence.proxy.async_.shared__cta()",
    'T.ptx["cp.async.bulk.global.shared::cta.bulk_group"]'
    "(output.ptr_to([0]), big.ptr_to([0]), 16)",
    "T.ptx.cp.async_.bulk.commit_group()",
)
WAIT_GROUP = "T.ptx.cp.async_.bulk.wait_group(0)"
SLEEP = "    T.cuda.nano_sleep(T.uint32(1))\n"


def _many(branches: int) -> str:
    """Lanes 0, 2, 3, ... wait, each in its own branch; lane 1 signals last."""
    lanes = [0, *range(2, 32)]
    return "".join(_branch(f"tid == {lanes[at % 31]}", _wait("a")) for at in range(branches))


def _in(outer: str, *blocks: str) -> str:
    """``blocks`` inside the ``if``, ``with`` or ``for`` of the line ``outer``."""
    inner = "".join(blocks).splitlines()
    return f"    {outer}:\n" + "".join(f"    {line}\n" for line in inner)


WARP_0 = "if T.cuda.warp_id() == 0"
WARP_1 = "if T.cuda.warp_id() == 1"
# A condition of the warp for which the lanes have to be compared.
FIRST_LANES = "if tid < 40"
BOTH = "if output[3] == 0"
BUMP = "output[1] = 5"


UNUSED = (
    "    value = output[3] + tid\n"
    + _branch("tid == 2", "output[2] = value")
    + SIGNALLER
    + "    unused = value * 2\n"
    + SYNC
)


def _deep(levels: int) -> str:
    """One waiting branch that ends ``levels`` blocks, each with statements behind it."""
    body = WAITER
    for level in range(levels):
        body = _in(WARP_0 if level % 2 else BOTH, body, _branch("tid == 2", BUMP))
    return body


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
    "signal_after_a_bulk_store": _branch("tid == 0", _wait("a"), "big[0] = 9")
    + _branch("tid == 1", *STORE, WAIT_GROUP, _arrive("a")),
    "bulk_store_after_the_wait": _branch("tid == 0", _wait("a"), *STORE, WAIT_GROUP)
    + _branch("tid == 1", "big[0] = 1", _arrive("a")),
    "signal_after_a_sleep": WAITER + SLEEP + SIGNALLER,
    "seven_branches_wait": _many(7) + WAITER + SIGNALLER,
    "sixteen_branches_wait": _many(16) + WAITER + SIGNALLER,
    "past_a_uniform_block": _in(WARP_0, WAITER) + SIGNALLER,
    "past_a_varying_block": _in(FIRST_LANES, WAITER) + SIGNALLER,
    "past_three_blocks": _in(BOTH, _in(FIRST_LANES, _in(WARP_0, WAITER))) + SIGNALLER,
    "past_blocks_that_go_on": _in(BOTH, _in(WARP_0, WAITER), _branch("tid == 3", BUMP))
    + SIGNALLER,
    "past_a_block_with_an_else": _in(WARP_0, WAITER)
    + _in("else", _branch("tid == 33", BUMP))
    + SIGNALLER,
    "past_an_else": _in(WARP_1, _branch("tid == 33", BUMP)) + _in("else", WAITER) + SIGNALLER,
    "past_an_else_of_lanes": _in("if tid == 5", _branch("tid == 5", BUMP))
    + _in("else", WAITER)
    + SIGNALLER,
    "past_a_block_that_starts_with_all_lanes": _in(
        WARP_0, "    T.cuda.warp_sync()\n", _branch("tid == 4", BUMP), WAITER
    )
    + SIGNALLER,
    "past_a_block_with_definitions": _in(
        WARP_0,
        "    first = output[3] + tid\n",
        "    second = first * 2\n",
        _branch("first == 0", _wait("a"), "output[0] = slot[0] + second"),
    )
    + SIGNALLER,
    "past_a_block_before_a_definition": _in(WARP_0, WAITER)
    + "    one = tid - 0\n"
    + _branch("one == 1", WRITE, _arrive("a"))
    + SYNC
    + _branch("one == 2", BUMP),
    # Nothing uses the last definition, and it reads one that the lanes need before the sync.
    "before_an_unused_definition": WAITER + UNUSED,
    "past_a_block_before_an_unused_definition": _in(WARP_0, WAITER) + UNUSED,
    "past_a_block_in_a_loop": _in(
        "for i in range(2)",
        _in(WARP_0, _branch("tid == 0", "T.cuda.mbarrier_wait(a.ptr_to([0]), i)", READ)),
        _branch("tid == 1", WRITE, _arrive("a")),
        SYNC,
    ),
    "past_a_block_in_both_directions": _in(
        WARP_0, _branch("tid == 0", _wait("a"), READ, _arrive("b"))
    )
    + _in(BOTH, _branch("tid == 1", WRITE, _arrive("a"), _wait("b"), "slot[0] = 8")),
    "past_ten_blocks": _deep(10) + SIGNALLER,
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
    "source_of_a_bulk_store_that_still_reads": _branch("tid == 0", _wait("a"), "big[0] = 9")
    + _branch("tid == 1", *STORE, _arrive("a")),
    # A bulk group belongs to one thread: lane 0 waits for its own, which is empty.
    "wait_group_of_another_thread": _branch(
        "tid == 0", _wait("a"), "T.ptx.cp.async_.bulk.commit_group()", WAIT_GROUP, "big[0] = 9"
    )
    + _branch("tid == 1", *STORE, _arrive("a")),
    "past_a_block_signal_before_the_write": _in(WARP_0, WAITER)
    + _branch("tid == 1", _arrive("a"), WRITE),
    "past_a_block_another_lane_did_not_wait": _in(WARP_0, WAITER)
    + SIGNALLER
    + _branch("tid == 2", "output[1] = slot[0]"),
    "past_three_blocks_read_before_the_wait": _in(
        BOTH, _in(FIRST_LANES, _in(WARP_0, _branch("tid == 0", READ, _wait("a"))))
    )
    + SIGNALLER,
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


TWICE = _branch("tid == 0", _wait("a")) + _branch("tid == 1", _arrive("a"), _arrive("a"))
INIT_AGAIN = _branch("tid == 0", _wait("b"), _arrive("a")) + _branch(
    "tid == 1", "T.ptx.mbarrier.init.shared.b64(a.ptr_to([0]), 1)", _arrive("b")
)


@pytest.mark.parametrize("checker", [synccheck, racecheck])
@pytest.mark.parametrize("body", [TWICE, INIT_AGAIN], ids=["arrive_twice", "init_again"])
def test_a_protocol_error_behind_the_wait_is_the_finding(checker, body) -> None:
    """As with the second thread in another warp, the finding is about the barrier."""

    same_warp = _kinds(checker(_kernel(body), _inputs()))
    other_warp = _kinds(checker(_kernel(body.replace("tid == 1", "tid == 32")), _inputs()))
    for kinds in (same_warp, other_warp):
        assert kinds and all(kind.startswith("mbarrier_") for kind in kinds)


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
    "past_a_block_both_wait": (
        _in(WARP_0, _branch("tid == 0", _wait("a"), _arrive("b")))
        + _in(BOTH, _branch("tid == 1", _wait("b"), _arrive("a"))),
        1,
    ),
    "past_a_block_wrong_count": (_in(BOTH, _in(WARP_0, WAITER)) + SIGNALLER, 2),
    "past_a_block_signal_behind_a_sync": (_in(BOTH, _in(WARP_0, WAITER)) + SYNC + SIGNALLER, 1),
}


@pytest.mark.parametrize(
    "body, count", [pytest.param(*value, id=name) for name, value in DEADLOCKS.items()]
)
@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_real_deadlock_stays_a_finding(checker, body, count) -> None:
    report = checker(_kernel(body, count), _inputs())
    assert _kinds(report) == {"deadlock"}
    assert _stuck(report) == {"in_this_order": True, "reason": None}
    assert IN_THIS_ORDER_TEXT in report.format()


IN_THIS_ORDER_TEXT = (
    "In the order the simulation ran the threads, no thread can run on: each one has "
    "ended or waits, and nothing is left that could end a wait."
)


def _stuck(report) -> dict:
    return report.native_payload["execution_error"]["stuck"]


# The GPU finishes these, or may; the simulation cannot run the lanes apart.
NOT_MODELED = {
    "signal_in_a_later_iteration": "    for i in range(2):\n"
    + _branch("tid == 1 and i == 1", _arrive("a"), indent=8)
    + _branch("tid == 0 and i == 0", _wait("a"), indent=8),
    "break_after_the_wait": "    for i in range(2):\n"
    + _branch("tid == 0", _wait("a"), "break", indent=8)
    + _branch("tid == 1 and i == 0", _arrive("a"), indent=8),
    "copy": _copy_in_else((_wait("a"),), ()),
    # A thread that goes on after the loop body would be in the next iteration.
    "signal_after_the_loop": _in("for i in range(2)", _branch("tid == 0 and i == 1", _wait("a")))
    + SIGNALLER,
    # The branch around the wait is one of lanes and has an instruction of all of them.
    "past_a_block_of_lanes_with_a_sync": _in(
        "if (tid >> 5) == 0", "    T.cuda.warp_sync()\n", WAITER
    )
    + SIGNALLER,
    # Whether a barrier still counts threads that have ended is not modeled.
    "sync_after_other_threads_ended": WAITER + _branch("T.cuda.warp_id() == 1", SYNC.strip()),
}


@pytest.mark.parametrize("body", [pytest.param(v, id=k) for k, v in NOT_MODELED.items()])
@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_what_the_simulation_cannot_run_apart_is_not_called_stuck(checker, body) -> None:
    report = checker(_kernel(body), _inputs())
    assert _kinds(report) == {"deadlock"}
    assert _stuck(report)["in_this_order"] is False
    assert _stuck(report)["reason"]
    text = report.format()
    assert "This does not prove that the GPU gets stuck" in text
    assert IN_THIS_ORDER_TEXT not in text


@pytest.mark.parametrize("checker", [synccheck, racecheck])
@pytest.mark.parametrize(
    "waiting_warp, signalling_thread, count",
    [
        pytest.param(1, 0, "dec.sync.aligned.u32(40)", id="dec"),
        pytest.param(0, 33, "dec.sync.aligned.u32(40)", id="dec_swapped"),
        pytest.param(1, 0, "inc.sync.aligned.u32(248)", id="inc"),
    ],
)
def test_a_warp_at_setmaxnreg_is_never_called_stuck(
    checker, waiting_warp, signalling_thread, count
) -> None:
    """PTX: a thread waits there for its own warp only. The simulation waits for the
    whole warpgroup, so it stops although the GPU finishes."""

    body = (
        _branch(f"T.cuda.warp_id() == {waiting_warp}", _wait("a"))
        + f"    T.ptx.setmaxnreg.{count}\n"
        + _branch(f"tid == {signalling_thread}", _arrive("a"))
    )
    report = checker(_kernel(body, block=128), _inputs())
    assert _stuck(report)["in_this_order"] is False
    assert "is in setmaxnreg" in _stuck(report)["reason"]
    assert IN_THIS_ORDER_TEXT not in report.format()


def test_lanes_that_wait_for_another_barrier_are_not_called_free() -> None:
    """One instruction, one barrier for each half of the warp; nobody signals."""

    init = [f"T.ptx.mbarrier.init.shared.b64(pair.ptr_to([{at}]), 1)" for at in range(2)]
    body = (
        '    pair = T.alloc_shared((2,), "uint64")\n'
        + _branch("tid == 0", *init)
        + SYNC
        + _branch("tid < 32", "T.cuda.mbarrier_wait(pair.ptr_to([tid & 1]), 0)")
    )
    text = racecheck(_kernel(body), _inputs()).format()
    assert "at a wait that is not theirs" in text
    assert "do not wait themselves" not in text


def test_the_second_run_of_the_simulator_starts_from_the_inputs() -> None:
    """The first run has already added one to ``output[3]`` when it gets stuck."""

    memory = np.arange(8, dtype=np.int32)
    inputs = {"output": memory[2:6]}
    function = _kernel(_branch("tid == 0", "output[3] = output[3] + 1") + HANDOVER)
    result = Engine().run(transpile(function), inputs)
    assert result.outputs["output"].tolist() == [7, 3, 4, 6]
    assert memory.tolist() == [0, 1, 7, 3, 4, 6, 6, 7]


def test_an_error_of_the_kernel_in_the_second_run_of_the_simulator_is_raised() -> None:
    function = _kernel(HANDOVER + _branch("tid == 3", "output[5000] = 1"))
    with pytest.raises(NumSimExecutionError) as raised:
        Engine().run(transpile(function), _inputs())
    assert raised.value.kind == "oob"


def test_a_deadlock_of_the_simulator_stays_when_the_second_run_gets_stuck() -> None:
    with pytest.raises(NumSimExecutionError, match="executor deadlock after") as raised:
        Engine().run(transpile(_kernel(_branch("tid == 0", _wait("b")))), _inputs())
    assert raised.value.kind == "deadlock"


def test_every_lane_runs_the_same_statements_as_without_the_split() -> None:
    """A history per lane, which changes with a statement that is left out, repeated or moved."""

    steps = iter(range(1, 100))

    def step(value: str = "1") -> str:
        return f"output[tid] = (output[tid] * 5 + {value} * 3 + {next(steps)}) & 1048575"

    def line(value: str = "1") -> str:
        return f"    {step(value)}\n"

    def waiter(condition: str) -> str:
        return _branch(condition, step(), _wait("a"), step())

    body = (
        _branch("tid == 0", _arrive("a"))
        + SYNC
        + _in(
            WARP_0,
            line(),
            _in("if tid < 9", waiter("tid & 1 == 0"), "    kept = output[tid] + tid\n", line("kept"))
            + _in("else", line(), waiter("tid == 20")),
            line("tid"),
        )
        + _in("else", _in("for i in range(2)", waiter("tid == 33 + i"), line("i")), line())
        + "    total = output[tid] * 2\n"
        + line("total")
        + waiter("tid & 3 == 1")
        + "    unused = total + 1\n"
        + SYNC
        + line("total")
    )
    kernel = _kernel(body, size=64)

    def history(module) -> np.ndarray:
        return Engine().run(module, {"output": np.arange(64, dtype=np.int32)}).outputs["output"]

    whole = transpile(kernel)
    with lane_groups():
        split = transpile(kernel)
    assert "run_lane_groups" not in whole.rust_source
    assert split.rust_source.count("control::run_lane_groups(") >= 4
    np.testing.assert_array_equal(history(split), history(whole))


def test_the_finding_records_why_the_second_run_did_not_settle_it() -> None:
    """For who reads the record; the text of the report does not change."""

    whole = _branch("T.cuda.warp_id() == 0", _wait("a")) + SYNC + _branch("tid == 32", _arrive("a"))
    stuck = _branch("tid == 0", _wait("a")) + _in(BOTH, _branch("tid == 1", _wait("b")))
    for body, reason in (
        (NOT_MODELED["break_after_the_wait"], "no branch to split"),
        (stuck, "the second run ended in deadlock"),
    ):
        report = racecheck(_kernel(body), _inputs())
        (finding,) = report.findings
        assert finding.details["lane_groups"] == reason
        assert reason not in report.format()
    (finding,) = racecheck(_kernel(whole), _inputs()).findings
    assert "lane_groups" not in finding.details


def test_the_text_names_every_group_of_lanes_and_its_wait() -> None:
    body = _branch("tid == 0", _wait("a"), _arrive("b")) + _branch(
        "tid == 1", _wait("b"), _arrive("a")
    )
    text = racecheck(_kernel(body + SYNC), _inputs()).format()
    assert "Blocked warps 0, lanes 0: await mbarrier.try_wait" in text
    assert "Blocked warps 0, lanes 1: await mbarrier.try_wait" in text
    assert "Blocked warps 0, lanes 2-31: await cta_sync, which needs all lanes" in text
    assert "holds back" not in text


@pytest.mark.parametrize("branches", [40, 70])
def test_any_number_of_waiting_branches_leaves_a_result(branches) -> None:
    report = racecheck(_kernel(_many(branches) + SIGNALLER), _inputs())
    if _kinds(report):
        assert _kinds(report) == {"deadlock"}
        assert _stuck(report)["in_this_order"] is False
    else:
        assert report.verdict == "clean"


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_second_run_without_a_result_leaves_the_first(checker, monkeypatch) -> None:
    from tirx_harness.numsim import apart

    def crash(function, *arguments, **limits):
        return run_apart("os:abort", **limits)

    run_apart = apart.run_apart
    monkeypatch.setattr(apart, "run_apart", crash)
    report = checker(_kernel(HANDOVER), _inputs())
    assert _kinds(report) == {"deadlock"}
    assert _stuck(report)["in_this_order"] is False
    assert "SIGABRT" in report.native_payload["lane_groups"]
    assert (
        "The simulator ran the kernel again, with the lanes of a warp in turns; "
        "that run has no result: it was ended by SIGABRT." in report.format()
    )


ENDLESS = (
    "from tirx_harness.numsim.apart import start_cpu_limit\nstart_cpu_limit()\nwhile True: pass"
)


def _endless_second_run(monkeypatch) -> None:
    from tirx_harness.numsim import apart, second_run

    run_apart = apart.run_apart
    monkeypatch.setattr(second_run, "_LEAST_CPU_SECONDS", 1.0)
    monkeypatch.setattr(second_run, "_TIMES_FIRST_RUN", 0)
    monkeypatch.setattr(
        apart, "run_apart", lambda *_, **limits: run_apart("builtins:exec", ENDLESS, **limits)
    )


def _no_time_left(monkeypatch) -> None:
    monkeypatch.setenv("TIRX_GATE_LIMIT", f"600 {time.time() + 30:.0f}")


NO_RESULT = [
    pytest.param(
        _endless_second_run,
        "The simulator ran the kernel again, with the lanes of a warp in turns; "
        "that run has no result: it reached its limit of processor time.",
        id="processor_time",
    ),
    pytest.param(
        _no_time_left,
        "The simulator did not run the kernel again with the lanes of a warp in turns: "
        "there was no time left for it.",
        id="caller",
    ),
]


@pytest.mark.parametrize("limit, said", NO_RESULT)
@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_second_run_at_its_limit_leaves_the_deadlock_and_says_so(
    checker, limit, said, monkeypatch
) -> None:
    limit(monkeypatch)
    report = checker(_kernel(HANDOVER), _inputs())
    assert _kinds(report) == {"deadlock"}
    assert said in report.format()


@pytest.mark.parametrize("limit, said", NO_RESULT)
def test_the_simulator_says_why_its_second_run_has_no_result(limit, said, monkeypatch) -> None:
    limit(monkeypatch)
    with pytest.raises(NumSimExecutionError) as raised:
        Engine().run(transpile(_kernel(HANDOVER)), _inputs())
    assert raised.value.kind == "deadlock"
    assert str(raised.value).endswith(said)
    assert raised.value.finding["details"]["second_run"] == said


def _recorded(monkeypatch, module, transpile_name: str, run_name: str) -> list[str]:
    """The order in which a second run builds, starts its limit and runs."""

    from tirx_harness.numsim import apart

    steps: list[str] = []

    def record(owner, name: str, step: str) -> None:
        original = getattr(owner, name)

        def call(*arguments, **options):
            result = original(*arguments, **options) if step == "build" else None
            steps.append(step)
            return original(*arguments, **options) if step == "run" else result

        monkeypatch.setattr(owner, name, call)

    record(module, transpile_name, "build")
    record(apart, "start_cpu_limit", "limit")
    record(Engine, run_name, "run")
    return steps


@pytest.mark.parametrize("checker", ["synccheck", "racecheck"])
def test_the_build_does_not_count_against_the_limit_of_a_checker(checker, monkeypatch) -> None:
    from tirx_harness.numsim import checker_runner

    steps = _recorded(
        monkeypatch, checker_runner, "transpile_native_checker_artifact", f"run_{checker}_phase"
    )
    payload = checker_runner._lane_group_payload(checker, _kernel(HANDOVER), {"inputs": _inputs()})
    assert payload["verdict"] == "clean"
    assert steps == ["build", "limit", "run"]


def test_the_build_does_not_count_against_the_limit_of_the_simulator(monkeypatch) -> None:
    from tirx_harness.numsim import api

    engine, module = Engine(), transpile(_kernel(HANDOVER))
    bindings = engine._prepare_execution(module, _inputs(), outputs=None).bindings.to_payload()
    steps = _recorded(monkeypatch, api, "transpile", "_run_native")
    assert isinstance(api._run_lane_groups(engine, module, bindings, None), dict)
    assert steps == ["build", "limit", "run"]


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


SIGNAL_B_TWICE = _branch("tid == 2", _arrive("b"), _arrive("b"))


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_phase_nobody_waits_for_is_no_error_in_the_second_run(checker) -> None:
    report = checker(_kernel(HANDOVER + SIGNAL_B_TWICE), _inputs())
    assert report.verdict == "clean", report.findings


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_later_wait_in_the_second_run_reports_the_skipped_phase(checker) -> None:
    """The first run gets stuck before the skip, so only the second one can see it."""

    body = HANDOVER + SIGNAL_B_TWICE + SYNC + _branch("tid == 32", _wait("b"))
    assert "mbarrier_arrive_before_consumption" in _kinds(checker(_kernel(body), _inputs()))


MISALIGNED = (
    "pair = T.alloc_local((2,), 'int32')",
    "T.ptx.ld.shared.v2.s32(pair[0], pair[1], big.ptr_to([1]))",
    "output[2] = pair[0]",
)


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_the_type_of_an_error_decides_whether_the_second_run_is_kept(checker) -> None:
    """A misaligned load has the kind ``engine_error``; its type says it is the kernel's."""

    report = checker(_kernel(HANDOVER + _branch("tid == 3", *MISALIGNED)), _inputs())
    (finding,) = [item for item in report.findings if item.kind == "engine_error"]
    assert finding.details["error_type"] == "misaligned_load"


def test_an_error_in_a_lane_group_has_its_type_and_its_line() -> None:
    function = _kernel(HANDOVER + _branch("tid == 3", *MISALIGNED))
    with pytest.raises(NumSimExecutionError) as raised:
        Engine().run(transpile(function), _inputs())
    assert (raised.value.kind, raised.value.error_type) == ("engine_error", "misaligned_load")
    operation = raised.value.finding["details"]["operation"]
    assert operation["source"]["source_span"] is not None
