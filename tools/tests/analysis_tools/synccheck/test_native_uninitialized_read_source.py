"""Uninitialized operands retain their read site, rather than the kernel's last op."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from tirx_harness import numsim
from tirx_harness.numsim.checkers import _run_racecheck, _run_synccheck
from tvm_tirx.script import tirx as T


@T.function
def repeated_uninitialized_operand(output: T.Tensor((128,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    value = T.alloc_local((1,), "uint32")
    T.ptx.st.global_.u32(output.ptr_to([warp * 64 + lane]), value[0])  # first read
    T.cuda.cta_sync()
    T.ptx.st.global_.u32(output.ptr_to([warp * 64 + 32 + lane]), value[0])  # second read
    value[0] = 42  # final statement is unrelated to the invalid reads


@T.function
def many_uninitialized_operands(output: T.Tensor((147456,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=288, block=256))
    value = T.alloc_local((1,), "uint32")
    thread = T.cuda.block_idx("x") * 256 + T.cuda.thread_idx("x")
    T.ptx.st.global_.u32(output.ptr_to([thread]), value[0])
    T.ptx.st.global_.u32(output.ptr_to([73728 + thread]), value[0])


def _many_reads():
    return {"output": np.zeros(147456, np.uint32)}


def _assert_a_few_of_each_statement(reviews, counts):
    # Each statement reads in 73,728 threads. The first alone would fill any
    # bound on all reviews together and hide the second.
    statements = Counter((item["kernel_index"], item["source_op_id"]) for item in reviews)
    assert list(statements.values()) == [64, 64]
    assert {item["global_warp_id"] for item in reviews} == {0, 1}
    assert counts["uninitialized_read_reviews_total"] == 2 * 73728
    assert counts["uninitialized_read_reviews_dropped"] == 2 * (73728 - 64)


@pytest.mark.parametrize(
    "checker", [_run_synccheck, _run_racecheck], ids=["synccheck", "racecheck"]
)
def test_uninitialized_read_advisories_are_bounded_and_counted(checker):
    report = checker(many_uninitialized_operands, inputs=_many_reads())
    native = report.native_payload
    assert report.verdict == "review"
    _assert_a_few_of_each_statement(native["advisories"], native)


@pytest.mark.parametrize("workers", [1, 8])
def test_uninitialized_read_diagnostics_are_bounded_and_counted(workers, tmp_path):
    module = numsim.transpile(many_uninitialized_operands, cache_dir=tmp_path)
    result = numsim.Engine(max_workers=workers).run(module, _many_reads())
    assert result.verdict == "review"
    _assert_a_few_of_each_statement(result.diagnostics, result.stats)


@pytest.mark.parametrize(
    "checker", [_run_synccheck, _run_racecheck], ids=["synccheck", "racecheck"]
)
def test_uninitialized_read_records_consuming_statements_and_offsets(checker):
    report = checker(repeated_uninitialized_operand, inputs={"output": np.zeros(128, np.uint32)})
    findings = [finding for finding in report.findings if finding.kind == "uninitialized_read"]
    assert report.verdict == "review"
    assert len(findings) == 128  # two reads of each of the 64 lane-private registers
    lines = Path(__file__).read_text().splitlines()
    expected = {
        index
        for index, line in enumerate(lines, 1)
        if line.rstrip().endswith(("# first read", "# second read"))
    }
    seen = set()
    for finding in findings:
        details = finding.details
        assert details["space"] == "register"
        assert "source_anchor" not in details
        source = details["source"]
        assert source["kind"] == "Call"
        line = source["source_span"]["line"]
        assert line in expected, details
        assert details["byte_len"] == 4
        assert details["first_uninitialized_byte"] == details["byte_offset"]
        seen.add((line, details["global_warp_id"]))
    assert seen == {(line, warp) for line in expected for warp in (0, 1)}
    assert {finding.details["byte_offset"] for finding in findings} == {
        lane * 4 for lane in range(32)
    }
