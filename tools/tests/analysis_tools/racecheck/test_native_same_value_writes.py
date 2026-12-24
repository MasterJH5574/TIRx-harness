"""Unordered writes of the same bytes are noted, not refused; every other race still is."""

from __future__ import annotations

import numpy as np
import pytest

from tirx_harness import racecheck
from tvm_tirx.script import tirx as T

# Which two threads write: of one warp, of two warps of one block, of two blocks.
LANES, WARPS, BLOCKS = 0, 1, 2


@T.function
def global_pair(
    pair: T.int32,
    form: T.int32,
    source: T.Tensor((8,), "int32"),
    target: T.Tensor((8,), "int32"),
):
    """Writers 0 and 1 store source[writer] to target[0], as `form` says."""
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=64))
    block = T.cuda.block_idx("x")
    thread = T.cuda.thread_idx("x")
    writer = T.local_scalar("int32")
    writer = T.int32(-1)
    if (block == 0) and (thread == 0):
        writer = T.int32(0)
    if (pair == 0) and (block == 0) and (thread == 1):
        writer = T.int32(1)
    if (pair == 1) and (block == 0) and (thread == 32):
        writer = T.int32(1)
    if (pair == 2) and (block == 1) and (thread == 0):
        writer = T.int32(1)
    if writer >= 0:
        value: T.let = source[writer]
        if form == 0:
            T.ptx.st.global_.s32(target.ptr_to([0]), value)
        if form == 1:
            T.ptx.st.global_.v4.s32(target.ptr_to([0]), value, value, value, value)
        if form == 2:
            if writer == 0:
                T.ptx.st.global_.s32(target.ptr_to([0]), value)
            else:
                T.ptx.st.global_.s32(target.ptr_to([0]), value)
        if form == 3:
            T.ptx.st.global_.s32(target.ptr_to([0]), T.int32(7))
        if form == 4:
            if writer == 0:
                T.ptx.st.global_.s32(target.ptr_to([0]), T.int32(7))
            else:
                T.ptx.st.global_.s32(target.ptr_to([0]), T.int32(8))
        if form == 5:
            if writer == 0:
                T.ptx.st.global_.s32(target.ptr_to([0]), value)
            else:
                T.ptx.st.global_.v4.s32(target.ptr_to([0]), value, value, value, value)
        if form == 6:
            if writer == 0:
                T.ptx.st.global_.s32(target.ptr_to([0]), value)
            else:
                T.ptx.st.relaxed.gpu.global_.s32(target.ptr_to([0]), value)
        if form == 7:
            if writer == 0:
                target[1] = target[0]
            T.ptx.st.global_.s32(target.ptr_to([0]), value)


@T.function
def shared_pair(
    pair: T.int32,
    form: T.int32,
    source: T.Tensor((8,), "int32"),
    target: T.Tensor((8,), "int32"),
):
    """The same in shared memory; thread 5 reads the word back after a barrier."""
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    thread = T.cuda.thread_idx("x")
    shared = T.alloc_shared((8,), "int32")
    writer = T.local_scalar("int32")
    writer = T.int32(-1)
    if thread == 0:
        writer = T.int32(0)
    if (pair == 0) and (thread == 1):
        writer = T.int32(1)
    if (pair == 1) and (thread == 32):
        writer = T.int32(1)
    if form == 7:
        if thread < 8:
            shared[thread] = T.int32(0)
        T.cuda.cta_sync()
    if writer >= 0:
        value: T.let = source[writer]
        if form == 2:
            if writer == 0:
                T.ptx.st.shared.s32(shared.ptr_to([0]), value)
            else:
                T.ptx.st.shared.s32(shared.ptr_to([0]), value)
        if form == 4:
            if writer == 0:
                T.ptx.st.shared.s32(shared.ptr_to([0]), T.int32(7))
            else:
                T.ptx.st.shared.s32(shared.ptr_to([0]), T.int32(8))
        if form == 5:
            if writer == 0:
                T.ptx.st.shared.s32(shared.ptr_to([0]), value)
            else:
                T.ptx.st.shared.v4.s32(shared.ptr_to([0]), value, value, value, value)
        if form == 7:
            if writer == 0:
                target[1] = shared[0]
            T.ptx.st.shared.s32(shared.ptr_to([0]), value)
        if (form == 0) or (form == 8):
            T.ptx.st.shared.s32(shared.ptr_to([0]), value)
    if form != 8:
        T.cuda.cta_sync()
    if thread == 5:
        target[0] = shared[0]


@T.function
def warp_reduction(source: T.Tensor((32,), "float32"), target: T.Tensor((1,), "float32")):
    """All 32 lanes store the one sum every lane computed."""
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    total = T.local_scalar("float32")
    total = source[lane]
    for step in T.serial(5):
        total = total + T.cuda.__shfl_xor_sync(0xFFFFFFFF, total, T.int32(1) << step, 32)
    T.ptx.st.global_.f32(target.ptr_to([0]), total)


@T.function
def partial_sums(source: T.Tensor((32,), "float32"), target: T.Tensor((1,), "float32")):
    """Each lane stores its own partial sum: equal only on zeros."""
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    total = T.local_scalar("float32")
    total = source[lane]
    for step in T.serial(4):
        total = total + T.cuda.__shfl_xor_sync(0xFFFFFFFF, total, T.int32(1) << step, 32)
    T.ptx.st.global_.f32(target.ptr_to([0]), total)


def outcome(kernel, **inputs):
    report = racecheck(kernel, inputs)
    payload = report.to_dict()
    races = [item for item in payload["findings"] if item["kind"] == "data_race"]
    return report, races, payload["native"]["same_value_writes"]


def of_pair(kernel, pair, form, values=(3, 3)):
    source = np.zeros(8, np.int32)
    source[:2] = values
    return outcome(kernel, pair=pair, form=form, source=source, target=np.zeros(8, np.int32))


def assert_noted(result, constant=False):
    report, races, notes = result
    assert (report.verdict, races) == ("clean", []), report.format()
    assert notes and all(note["comparisons"] > 0 for note in notes)
    assert {note["constant"] for note in notes} == {constant}
    assert "[NOTE] unordered write/write" in report.format()
    assert "the two writes store the same value" in report.format()
    # Only a literal is equal on any input: the report says that other writes are undecided.
    assert (report.note is None) == constant
    assert report.to_dict().get("note") == report.note
    if not constant:
        assert "does not cover unordered writes" in report.note
        assert report.format().splitlines()[1] == report.note


def assert_refused(result, differ=False):
    report, races, _ = result
    assert report.verdict == "error", report.format()
    assert races
    assert any("store different values" in race["message"] for race in races) == differ
    return races


GLOBAL_PAIRS = (LANES, WARPS, BLOCKS)
CASES = [(global_pair, pair) for pair in GLOBAL_PAIRS] + [
    (shared_pair, pair) for pair in (LANES, WARPS)
]


@pytest.mark.parametrize(("kernel", "pair"), CASES)
def test_one_store_of_two_threads(kernel, pair):
    assert_noted(of_pair(kernel, pair, 0))
    assert_refused(of_pair(kernel, pair, 0, (3, 4)), differ=True)


@pytest.mark.parametrize(("kernel", "pair"), CASES)
def test_two_stores(kernel, pair):
    assert_noted(of_pair(kernel, pair, 2))
    assert_refused(of_pair(kernel, pair, 2, (3, 4)), differ=True)


@pytest.mark.parametrize("pair", GLOBAL_PAIRS)
def test_a_vector_store_compares_all_its_bytes(pair):
    assert_noted(of_pair(global_pair, pair, 1))
    assert_refused(of_pair(global_pair, pair, 1, (3, 4)), differ=True)


@pytest.mark.parametrize("pair", GLOBAL_PAIRS)
def test_a_literal_is_the_same_value_on_any_input(pair):
    assert_noted(of_pair(global_pair, pair, 3), constant=True)


@pytest.mark.parametrize(("kernel", "pair"), CASES)
def test_different_literals_are_refused(kernel, pair):
    assert_refused(of_pair(kernel, pair, 4), differ=True)


@pytest.mark.parametrize(("kernel", "pair"), CASES)
def test_partly_overlapping_writes_stay_refused(kernel, pair):
    assert_refused(of_pair(kernel, pair, 5))


@pytest.mark.parametrize("pair", GLOBAL_PAIRS)
def test_a_strong_store_of_the_same_value_stays_refused(pair):
    assert_refused(of_pair(global_pair, pair, 6))


@pytest.mark.parametrize(("kernel", "pair"), CASES)
def test_a_read_the_first_writer_made_still_races(kernel, pair):
    """Writer 0 reads the word before it stores: writer 1 is unordered with that read, too."""
    races = assert_refused(of_pair(kernel, pair, 7))
    assert {race["details"]["access_pair"] for race in races} & {"read_write", "write_read"}


def test_an_unordered_read_of_the_word_is_refused():
    races = assert_refused(of_pair(shared_pair, WARPS, 8))
    assert {race["details"]["access_pair"] for race in races} & {"read_write", "write_read"}


def test_all_lanes_storing_one_reduced_value():
    source = np.arange(1, 33, dtype=np.float32)
    assert_noted(outcome(warp_reduction, source=source, target=np.zeros(1, np.float32)))


def test_a_difference_shows_only_on_inputs_that_have_one():
    target = np.zeros(1, np.float32)
    assert_noted(outcome(partial_sums, source=np.zeros(32, np.float32), target=target))
    source = np.arange(1, 33, dtype=np.float32)
    assert_refused(outcome(partial_sums, source=source, target=target), differ=True)
