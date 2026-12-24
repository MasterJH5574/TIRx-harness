"""``phaseParity`` counts by its integer parity in NumSim and in both checkers.

PTX ISA 9.5, 9.7.15.16.19: "the 32-bit unsigned integer operand phaseParity, whose
integer parity denotes either the current phase or the immediately preceding phase".
A running phase number is therefore as good as 0 or 1, and a wrong one is as wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tvm_tirx.script import tirx as T

ROUNDS = 5

# The operand for phase ``n``; every one has the parity of ``n``.
REFERENCE = "(({n}) % 2)"
OPERANDS = {
    "running": "({n})",
    "two_or_three": "(({n}) % 2 + 2)",
    "large_int32": "(({n}) + 2147483600)",
    "negative": "(({n}) - 64)",
    "large_uint32": '(T.cast({n}, "uint32") + T.uint32(4294967200))',
}

WAITS = {
    "blocking": "T.cuda.mbarrier_wait({barrier}, {operand})",
    "blocking_cluster": "T.cuda.mbarrier_wait_acquire_cluster({barrier}, {operand})",
    "try_wait": (
        "T.ptx.mbarrier.try_wait.parity.shared.b64("
        'done[0], {barrier}, T.cast({operand}, "uint32"), T.uint32(64))'
    ),
    "test_wait": (
        "T.ptx.mbarrier.test_wait.parity.shared.b64("
        'done[0], {barrier}, T.cast({operand}, "uint32"))'
    ),
    "test_wait_conditional": (
        'T.ptx["mbarrier.test_wait.parity.phase_type::conditional.shared.b64"]('
        'done[0], {barrier}, T.cast({operand}, "uint32"))'
    ),
}


def _wait(form: str, barrier: str, operand: str, indent: int) -> str:
    call = WAITS[form].format(barrier=barrier, operand=operand)
    if form.startswith("blocking"):
        return call
    pad = " " * indent
    return f"done[0] = T.uint32(0)\n{pad}while done[0] == T.uint32(0):\n{pad}    {call}"


def ping_pong(form: str, operand: str, consumer_phase: str = "k", unroll: bool = False):
    """One producer and one consumer warp hand a single slot back and forth.

    Round ``k`` completes phase ``k`` of ``full``. ``consumer_phase`` is the phase the
    consumer waits for: anything without the parity of ``k`` is a wrong-phase bug.
    """
    rounds = f"T.unroll({ROUNDS})" if unroll else f"T.serial({ROUNDS})"
    full = _wait(form, "full.ptr_to([0])", operand.format(n=consumer_phase), 12)
    empty = _wait(form, "empty.ptr_to([0])", operand.format(n="k - 1"), 16)
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor(({ROUNDS},), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    slot = T.alloc_shared((1,), "int32")
    full = T.alloc_shared((1,), "uint64")
    empty = T.alloc_shared((1,), "uint64")
    done = T.alloc_local((1,), "uint32")
    if (warp == 0) and (lane == 0):
        T.ptx.mbarrier.init.shared.b64(full.ptr_to([0]), 1)
        T.ptx.mbarrier.init.shared.b64(empty.ptr_to([0]), 1)
        slot[0] = -1
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if (warp == 0) and (lane == 0):
        for k in {rounds}:
            if k > 0:
                {empty}
            slot[0] = k + 100
            T.ptx.mbarrier.arrive.shared.b64(full.ptr_to([0]))
    if (warp == 1) and (lane == 0):
        for k in {rounds}:
            {full}
            output[k] = slot[0]
            T.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([0]))
""",
        {"T": T},
    )


def _inputs() -> dict:
    return {"output": np.zeros(ROUNDS, dtype=np.int32)}


def _outcome(checker, function) -> tuple:
    report = checker(function, _inputs())
    return report.verdict, sorted({finding.kind for finding in report.findings})


@pytest.mark.parametrize("name", OPERANDS)
@pytest.mark.parametrize("form", WAITS)
def test_a_phase_operand_of_the_right_parity_is_clean(form, name, tmp_path):
    function = ping_pong(form, OPERANDS[name])
    module = numsim.transpile(function, cache_dir=tmp_path)
    result = numsim.Engine().run(module, _inputs())
    np.testing.assert_array_equal(result.outputs["output"], np.arange(ROUNDS) + 100)
    for checker in (synccheck, racecheck):
        report = checker(function, _inputs())
        assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("value", [0, 1, 2, 3, 4094, 4095, 2**31 - 2, 2**31 - 1])
def test_a_literal_phase_operand_is_clean(value):
    # Unrolled, as a kernel written with a Python loop is: the operand is a constant.
    function = ping_pong("blocking", f"(({{n}}) % 2 + {value - value % 2})", unroll=True)
    for checker in (synccheck, racecheck):
        report = checker(function, _inputs())
        assert report.verdict == "clean", report.format()


# The wrong parity in every round, and in the third round only.
WRONG = {"every_round": "k + 1", "one_round": 'k + T.cast(k == 2, "int32")'}


@pytest.mark.parametrize("bug", WRONG)
@pytest.mark.parametrize("name", OPERANDS)
def test_a_phase_operand_of_the_wrong_parity_is_still_found(name, bug):
    reference = ping_pong("blocking", REFERENCE, WRONG[bug])
    function = ping_pong("blocking", OPERANDS[name], WRONG[bug])
    outcomes = {}
    for checker in (synccheck, racecheck):
        outcomes[checker] = _outcome(checker, function)
        assert outcomes[checker] == _outcome(checker, reference)
        assert "mbarrier_invalid_phase" not in outcomes[checker][1]
    assert outcomes[racecheck][0] == "error"


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_a_wait_on_an_uninitialized_barrier_is_still_refused(checker):
    source = '''@T.function
def kernel(output: T.Tensor((1,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    barrier = T.alloc_shared((1,), "uint64")
    if T.cuda.lane_id() == 0:
        T.cuda.mbarrier_wait(barrier.ptr_to([0]), 3)
        output[0] = 1
'''
    report = checker(
        tvm_tirx.script.from_source(source, {"T": T}), {"output": np.zeros(1, dtype=np.int32)}
    )
    assert report.verdict == "error", report.format()
