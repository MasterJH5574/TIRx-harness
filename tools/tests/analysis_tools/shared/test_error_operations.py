"""An execution error of either checker names the kernel operations it is about."""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tirx_harness import racecheck, synccheck

_SM100 = {"cuda": {"arch": "sm_100a"}}
_COPY = '"async", "ca", "shared", "global"'
_ARRIVE = '"async", "mbarrier", "arrive", "noinc", "shared", "b64"'


def _copy_then_wait(source, arrivals):
    lane = txl.thread_id()
    pool = txl.smem_pool()
    staged = pool.alloc([64], "float32")
    bar = pool.alloc([1], "uint64", align=8)
    with txl.if_(lane == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(arrivals))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    txl.ptx["cp.async.ca.shared.global"](
        staged.ptr_to([lane]), source.ptr_to([lane]), txl.uint32(4), txl.uint32(4)
    )
    txl.ptx["cp.async.mbarrier.arrive.noinc.shared.b64"](bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)


@txl.kernel()
def too_few_arrivals(source: txl.Tensor((64,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64), backend_config=_SM100)
    _copy_then_wait(source, 65)


@txl.kernel()
def late_arrive(source: txl.Tensor((64,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64), backend_config=_SM100)
    _copy_then_wait(source, 32)


@txl.kernel()
def uncommitted_copies(source: txl.Tensor((64,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64), backend_config=_SM100)
    lane = txl.thread_id()
    pool = txl.smem_pool()
    staged = pool.alloc([128], "float32")
    txl.ptx["cp.async.ca.shared.global"](
        staged.ptr_to([lane]), source.ptr_to([lane]), txl.uint32(4), txl.uint32(4)
    )
    txl.ptx["cp.async.ca.shared.global"](
        staged.ptr_to([lane + 64]), source.ptr_to([lane]), txl.uint32(4), txl.uint32(4)
    )


@txl.kernel()
def many_uncommitted_copies(source: txl.Tensor((64,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64), backend_config=_SM100)
    lane = txl.thread_id()
    staged = txl.smem_pool().alloc([70 * 64], "float32")
    for copy in range(70):
        txl.ptx["cp.async.ca.shared.global"](
            staged.ptr_to([lane + copy * 64]), source.ptr_to([lane]), txl.uint32(4), txl.uint32(4)
        )


def _only_error(check, kernel):
    report = check(kernel.func, {"source": np.zeros(64, dtype=np.float32)})
    assert report.verdict == "error", report.to_dict()
    (finding,) = [one for one in report.findings if one.status == "error"]
    return finding


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_a_deadlock_names_the_blocked_waits(check):
    finding = _only_error(check, too_few_arrivals)
    assert finding.kind == "deadlock"
    blocked = finding.details["blocked_operations"]
    assert {item["warp_id"] for item in blocked} == {0, 1}
    assert {item["operation"]["source_op_id"] for item in blocked} == {
        finding.details["operation"]["source_op_id"]
    }
    assert "mbarrier_wait" in finding.details["operation"]["source"]["source_text"]


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_an_uncommitted_copy_names_every_copy(check):
    finding = _only_error(check, uncommitted_copies)
    assert finding.kind == "completion_source_not_quiescent"
    operations = [finding.details["operation"], *finding.details["related_operations"]]
    assert len({operation["source_op_id"] for operation in operations}) == 2
    assert finding.details["related_operation_count"] == 1
    assert all(_COPY in operation["source"]["source_text"] for operation in operations)


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_related_operations_are_bounded_and_counted(check):
    report = check(many_uncommitted_copies.func, {"source": np.zeros(64, dtype=np.float32)})
    (finding,) = [one for one in report.findings if one.status == "error"]
    assert len(finding.details["related_operations"]) == 64
    assert finding.details["related_operation_count"] == 69
    assert "Related: 5 more operations" in report.format()


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_a_completion_the_checker_cannot_apply_names_the_arrive(check):
    # An engine that counts a late arrive to the next phase has no such stop here.
    report = check(late_arrive.func, {"source": np.zeros(64, dtype=np.float32)})
    for finding in report.findings:
        if finding.kind == "completion_source_operation_failed":
            assert _ARRIVE in finding.details["operation"]["source"]["source_text"]
