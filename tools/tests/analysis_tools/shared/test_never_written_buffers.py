"""A finished analysis names the buffers that no thread wrote to, and only those."""

from __future__ import annotations

import numpy as np
import pytest

from tirx_harness.numsim.api import ExecutionSubset
from tirx_harness.numsim.checkers import _run_racecheck, _run_synccheck
from tvm_tirx.script import tirx as T

CHECKERS = pytest.mark.parametrize(
    "checker", [_run_synccheck, _run_racecheck], ids=["synccheck", "racecheck"]
)


@T.function
def one_of_two_outputs(
    source: T.Tensor((8192,), "uint32"),
    first: T.Tensor((8192,), "uint32"),
    second: T.Tensor((8192,), "uint32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=64))
    thread = T.cuda.block_idx("x") * 64 + T.cuda.thread_idx("x")
    if source[thread] != 0:
        second[thread] = source[thread]
    first[8191 - thread] = source[thread]


@T.function
def two_threads_write_one_element(first: T.Tensor((64,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    first[0] = T.cuda.thread_idx("x")


def arrays(value=0):
    return {
        "source": np.full(8192, value, np.uint32),
        "first": np.zeros(8192, np.uint32),
        "second": np.zeros(8192, np.uint32),
    }


def named(report):
    assert "never_written_allocations" not in report.native_payload
    names = report.native_payload.get("never_written_buffers")
    return names and sorted(names)


@CHECKERS
def test_a_store_that_no_thread_reaches_leaves_its_buffer_unwritten(checker):
    # The stores to `first` hold the zeros that are there already: a write all the same.
    report = checker(one_of_two_outputs, inputs=arrays())
    assert report.verdict == "clean"
    assert named(report) == ["second", "source"]
    assert named(checker(one_of_two_outputs, inputs=arrays(7))) == ["source"]


@CHECKERS
def test_a_run_of_some_ctas_names_nothing(checker):
    report = checker(one_of_two_outputs, inputs=arrays(), subset=ExecutionSubset(cta_ids=(0,)))
    assert named(report) is None


def test_a_kernel_that_writes_every_buffer_has_none():
    inputs = {"first": np.zeros(64, np.uint32)}
    report = _run_racecheck(two_threads_write_one_element, inputs=inputs)
    assert report.verdict == "error"
    assert named(report) is None
