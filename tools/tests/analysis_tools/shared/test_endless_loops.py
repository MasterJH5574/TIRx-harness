"""A loop is called endless only when nothing in its body can change its condition.

Every other loop that keeps running is left to the iteration limit, which is no proof.
"""

import re
from pathlib import Path

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tvm_tirx.script import tirx as T

CHECKERS = pytest.mark.parametrize("checker", [synccheck, racecheck])

# name: (statements, the values the message names, None: it has none)
ENDLESS = {
    "forgotten_increment": (
        """
        T.ptx.ld.global_.s32(n, steps.ptr_to([0]))
        i = 0
        while i < n:
            output[tid] = i
        """,
        "`i`, `n`",
    ),
    "condition_of_constants": (
        """
        while lane >= 0:
            output[tid] = 1
        """,
        "`lane`",
    ),
    "true_as_condition": (
        """
        while True:
            output[tid] = 1
        """,
        None,
    ),
    "around_a_loop_that_ends": (
        """
        i = 0
        while i < 2:
            j = 0
            while j < 3:
                j = j + 1
        """,
        "`i`",
    ),
    "inside_a_loop_that_ends": (
        """
        for r in range(2):
            j = 0
            while j < r:
                output[tid] = j
        """,
        "`j`, `r`",
    ),
    "with_a_barrier_in_the_body": (
        """
        i = 0
        while i < 2:
            T.cuda.cta_sync()
        """,
        "`i`",
    ),
    "array_element": (
        """
        a[0] = 1
        while a[0] < 5:
            a_copy: T.let = a[0]
            output[tid] = a_copy
        """,
        "`a`",
    ),
    "one_lane_only": (
        """
        i = 0
        n = 0
        if lane == 5:
            n = 1
        while i < n:
            output[tid] = i
        """,
        "`i`, `n`",
    ),
    "value_loaded_before_the_loop": (
        """
        T.ptx.ld.global_.s32(n, steps.ptr_to([0]))
        while n != 0:
            for k in range(2):
                T.ptx.add.s32(t, n, k)
        """,
        "`n`",
    ),
}

# name: (statements, whether the loop ends within the iteration limit)
NOT_PROVEN = {
    "many_iterations": (
        """
        i = 0
        while i < 900:
            i = i + 1
        output[tid] = i
        """,
        True,
    ),
    "same_values_in_a_later_run_of_the_loop": (
        """
        for r in range(3):
            i = 0
            while i < 3:
                i = i + 1
            output[tid] = i
        """,
        True,
    ),
    "each_lane_leaves_at_its_own_iteration": (
        """
        i = 0
        while i < lane:
            i = i + 1
        output[tid] = i
        """,
        True,
    ),
    "increment_every_other_iteration": (
        """
        i = 0
        t = 0
        while i < 3:
            t = t ^ 1
            if t == 0:
                i = i + 1
        """,
        True,
    ),
    "increment_after_a_continue": (
        """
        i = 0
        t = 0
        while i < 3:
            t = t ^ 1
            if t == 1:
                continue
            i = i + 1
        """,
        True,
    ),
    "increment_after_a_break_of_an_inner_loop": (
        """
        i = 0
        t = 0
        while i < 3:
            t = t + 1
            for k in range(2):
                if t < 5:
                    break
                i = i + 1
        """,
        True,
    ),
    "increment_through_a_bound_value": (
        """
        i = 0
        t = 0
        while i < 3:
            t = t ^ 1
            go: T.let = t == 0
            step: T.let = T.if_then_else(go, 1, 0)
            i = i + step
        """,
        True,
    ),
    "increment_chosen_by_an_index": (
        """
        i = 0
        t = 0
        a[0] = 0
        a[1] = 1
        while i < 3:
            i = i + a[t]
            t = t ^ 1
        """,
        True,
    ),
    "increment_by_an_instruction": (
        """
        i = 0
        while i < 3:
            T.ptx.add.s32(i, i, 1)
        """,
        True,
    ),
    "another_warp_ends_it": (
        """
        if warp == 0:
            while signal[0] == 0:
                T.evaluate(0)
        else:
            for r in range(100):
                output[tid] = r
            if lane == 0:
                signal[0] = 1
        """,
        True,
    ),
    "break_on_a_loaded_value": (
        """
        if warp == 0:
            while lane >= 0:
                T.ptx.ld.volatile.global_.s32(n, signal.ptr_to([0]))
                if n != 0:
                    break
        else:
            for r in range(100):
                output[tid] = r
            if lane == 0:
                signal[0] = 1
        """,
        True,
    ),
    "a_loaded_value_decides_the_increment": (
        """
        if warp == 0:
            i = 0
            while i < 2:
                if signal[0] != 0:
                    i = i + 1
        else:
            for r in range(100):
                output[tid] = r
            if lane == 0:
                signal[0] = 1
        """,
        True,
    ),
    "atomic_result": (
        """
        n = 0
        while n < 200:
            n = T.cuda.atomic_add(signal.ptr_to([0]), 1)
        """,
        True,
    ),
    "vote_of_other_lanes": (
        """
        i = lane
        while T.cuda.any_sync(-1, i > 0) != 0:
            if i > 0:
                i = i - 1
        """,
        True,
    ),
    "increment_through_a_pointer": (
        """
        t = 0
        a[0] = 0
        while a[0] < 3:
            t = t + 1
            T.ptx.st.s32(a.ptr_to([0]), t)
        """,
        True,
    ),
    # These never end, but their condition or a `break` could change.
    "break_that_never_comes": (
        """
        i = 0
        while lane >= 0:
            output[tid] = i
            if i == 3:
                break
        """,
        False,
    ),
    "two_values_in_turn": (
        """
        i = 0
        while i != 2:
            i = i ^ 1
        """,
        False,
    ),
    "stops_changing": (
        """
        i = 0
        while i != 100:
            if i < 5:
                i = i + 1
        """,
        False,
    ),
    "continue_skips_the_increment": (
        """
        i = 0
        while i < 4:
            if i == 2:
                continue
            i = i + 1
        """,
        False,
    ),
    "nobody_ends_the_wait": (
        """
        while signal[0] == 0:
            T.evaluate(0)
        """,
        False,
    ),
    "steps_over_its_end": (
        """
        i = 0
        while i != 7:
            i = i + 2
        """,
        False,
    ),
    "clock": (
        """
        while T.cuda.mov_sreg(32, "clock") == 0:
            T.evaluate(0)
        """,
        False,
    ),
    "floating_point": (
        """
        x = 1.0
        while x > 0.5:
            x = x * 1.0
        """,
        False,
    ),
}

_HEAD = """@T.function
def kernel(
    signal: T.Tensor((1,), "int32"),
    steps: T.Tensor((1,), "int32"),
    output: T.Tensor((64,), "int32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    tid = warp * 32 + lane
    a = T.alloc_local((2,), "int32")
    i = T.local_scalar("int32")
    j = T.local_scalar("int32")
    n = T.local_scalar("int32")
    t = T.local_scalar("int32")
    x = T.local_scalar("float32")
"""


def _kernel(statements: str):
    body = "".join(line[4:] + "\n" for line in statements.strip("\n").splitlines())
    return tvm_tirx.script.from_source(_HEAD + body, {"T": T})


def _arguments():
    return {
        "signal": np.zeros(1, dtype=np.int32),
        "steps": np.full(1, 4, dtype=np.int32),
        "output": np.zeros(64, dtype=np.int32),
    }


def _run(statements: str, cache_dir):
    module = numsim.transpile(_kernel(statements), cache_dir=cache_dir)
    return numsim.Engine(native_loop_iteration_budget=1_000).run(module, _arguments())


@pytest.mark.parametrize("name", ENDLESS)
def test_a_loop_that_cannot_change_its_condition_is_endless(name, tmp_path):
    statements, names = ENDLESS[name]
    with pytest.raises(numsim.NumSimExecutionError) as caught:
        _run(statements, tmp_path)
    assert caught.value.error_type == "endless_loop"
    message = caught.value.finding["message"]
    assert "the loop never ends" in message
    if names is None:
        assert "its condition is constant" in message
    else:
        assert f"({names})" in re.sub(r" of line \d+", "", message)


@txl.kernel()
def kernel_with_an_endless_loop(output: txl.Tensor((32,), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    i = txl.local_scalar("int32", init=0)  # the variable
    with txl.while_(i < 2):  # the loop
        txl.ptx.st.global_.b32(output.ptr_to([txl.cuda.lane_id()]), i)
        i += 1  # rebinds the Python name only


def test_the_error_names_the_lines_of_the_loop_and_of_its_variables():
    report = synccheck(kernel_with_an_endless_loop.func, {"output": np.zeros(32, dtype=np.int32)})
    (finding,) = report.findings
    line = finding.details["operation"]["source"]["source_span"]["line"]
    lines = Path(__file__).read_text().splitlines()
    assert lines[line - 1].endswith("# the loop")
    declared = next(n for n, text in enumerate(lines, 1) if text.endswith("# the variable"))
    assert f" of line {declared})" in finding.message


@pytest.mark.parametrize("name", NOT_PROVEN)
def test_a_loop_that_can_end_is_never_called_endless(name, tmp_path):
    statements, ends = NOT_PROVEN[name]
    if ends:
        _run(statements, tmp_path)
        return
    with pytest.raises(numsim.NumSimExecutionError) as caught:
        _run(statements, tmp_path)
    assert caught.value.kind == "native_loop_iteration_limit"


@pytest.mark.parametrize(
    "stop", ["T.cuda.trap_when_assert_failed(t < 5)", 'T.assert_(t < 5, "GPU assertion")']
)
def test_a_loop_that_a_trap_stops_is_not_called_endless(stop, tmp_path):
    statements = f"""
        t = 0
        while lane >= 0:
            t = t + 1
            {stop}
        """
    with pytest.raises(numsim.NumSimExecutionError, match="GPU assertion"):
        _run(statements, tmp_path)


def test_only_the_lane_that_stays_is_named(tmp_path):
    with pytest.raises(numsim.NumSimExecutionError) as caught:
        _run(ENDLESS["one_lane_only"][0], tmp_path)
    assert caught.value.finding["details"]["lane"] == 5


def _error_type(finding):
    return (finding.details or {}).get("error_type")


@CHECKERS
def test_checkers_report_an_endless_loop_as_an_error(checker):
    report = checker(_kernel(ENDLESS["forgotten_increment"][0]), _arguments())
    assert report.verdict == "error"
    assert [_error_type(finding) for finding in report.findings] == ["endless_loop"]


@CHECKERS
@pytest.mark.parametrize("name", ["increment_after_a_continue", "break_on_a_loaded_value"])
def test_checkers_accept_a_loop_that_ends(checker, name):
    report = checker(_kernel(NOT_PROVEN[name][0]), _arguments())
    assert "endless_loop" not in [_error_type(finding) for finding in report.findings]
