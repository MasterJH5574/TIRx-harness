"""A race through a pointer outside its array names both arrays.

`left` and `right` are neighbours in shared memory, so a pointer past the end of
`left`, or before the start of `right`, reaches the other array.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tirx_harness import racecheck
from tirx_harness.numsim.checker_runner import _name_index_outside_view
from tirx_harness.numsim.transpiler.source_map import SourceSpan
from tvm_tirx.script import tirx as T


@T.function
def load_past_the_end(offset: T.int32):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    left = T.alloc_shared((32,), "uint32", align=16)
    right = T.alloc_shared((32,), "uint32", align=16)
    value = T.alloc_local((1,), "uint32")
    if warp == 0:
        T.ptx["ld.shared.u32"](value[0], left.ptr_to([lane + offset]))
    else:
        T.ptx["st.shared.u32"](right.ptr_to([lane]), T.uint32(1))


@T.function
def matrix_load_past_the_end(offset: T.int32):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    left = T.alloc_shared((32,), "uint32", align=16)
    right = T.alloc_shared((32,), "uint32", align=16)
    value = T.alloc_local((1,), "uint32")
    if warp == 0:
        T.ptx["ldmatrix.sync.aligned.m8n8.x1.shared.b16"](
            value[0], left.ptr_to([lane % 8 * 4 + offset])
        )
    else:
        T.ptx["st.shared.u32"](right.ptr_to([lane]), T.uint32(1))


@T.function
def store_before_the_start(offset: T.int32):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    left = T.alloc_shared((32,), "uint32", align=16)
    right = T.alloc_shared((32,), "uint32", align=16)
    value = T.alloc_local((1,), "uint32")
    if warp == 0:
        T.ptx["ld.shared.u32"](value[0], left.ptr_to([lane]))
    else:
        T.ptx["st.shared.u32"](right.ptr_to([lane - offset]), T.uint32(1))


@T.function
def plain_load_past_the_end(offset: T.int32):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    left = T.alloc_shared((32,), "uint32", align=16)
    value = T.alloc_local((1,), "uint32")
    value[0] = left[lane + offset]


def _native(kernel, offset):
    return racecheck(kernel, {"offset": offset}).to_dict()["native"]


def _sides(finding):
    return {side["access_kind"]: side for side in (finding["prior"], finding["current"])}


@pytest.mark.parametrize("kernel", [load_past_the_end, matrix_load_past_the_end])
def test_race_names_the_array_indexed_and_the_array_reached(kernel):
    (finding, *_) = _native(kernel, 32)["findings"]
    sides = _sides(finding)
    assert sides["read"]["indexed_view"] == {"name": "left", "byte_offset": 0, "byte_len": 128}
    assert "indexed_view" not in sides["write"]
    message = finding["message"]
    assert (
        f"; the read by warp 0 lane {sides['read']['lane']} indexes `left` (declared at " in message
    )
    assert "), bytes [0, 128); the race is outside it, in `right` (declared at " in message
    assert message.count("the race is outside it") == 1


def test_race_names_the_array_before_the_one_indexed():
    (finding, *_) = _native(store_before_the_start, 32)["findings"]
    message = finding["message"]
    assert "; the write by warp 1 lane " in message
    assert " indexes `right` (declared at " in message
    assert "), bytes [128, 256); the race is outside it, in `left` (declared at " in message


@T.function
def matrix_load_second_row_past_the_end():
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    left = T.alloc_shared((32,), "uint32", align=16)
    right = T.alloc_shared((32,), "uint32", align=16)
    value = T.alloc_local((1,), "uint32")
    if warp == 0:
        T.ptx["ldmatrix.sync.aligned.m8n8.x1.shared.b16"](
            value[0], left.ptr_to([lane % 8 * 4 + 32])
        )
    elif lane == 4:
        T.ptx["st.shared.u32"](right.ptr_to([lane]), T.uint32(1))


def test_matrix_load_names_the_arrays_before_the_row_lanes():
    (finding, *_) = racecheck(matrix_load_second_row_past_the_end, {}).to_dict()["native"][
        "findings"
    ]
    message = finding["message"]
    assert message.index("in `right`") < message.index("whose address is the operand of lane 1")


def _line(line):
    return SimpleNamespace(span=SourceSpan("/w/kernel.py", line, 1, line, 2))


def _access(kind, op_id):
    operation = {"kernel_index": 0, "global_warp_id": 0, "source_op_id": op_id}
    return {"space": "shared", "access_kind": kind, "lane": 3, "operation": operation}


def _message(views, accesses, prior, current):
    kernel = SimpleNamespace(
        source_map=[_line(7), _line(8)], shared_views=views, shared_accesses=accesses
    )
    details = {
        "kind": "data_race",
        "message": "race",
        "prior": prior,
        "current": current,
        "overlap": {"byte_offset": 128, "byte_end": 132},
    }
    _name_index_outside_view(details, [kernel])
    return details["message"]


def test_equally_named_arrays_are_told_apart_by_their_lines():
    message = _message(
        (("v", 0, 128, 0), ("v", 128, 128, 1)),
        ((5, 0, "address"), (6, 1, "address")),
        _access("read", 5),
        _access("write", 6),
    )
    assert message == (
        "race; the read by warp 0 lane 3 indexes the array declared at kernel.py:7, "
        "bytes [0, 128); the race is outside it, in the array declared at kernel.py:8"
    )


def test_race_in_no_listed_array_says_only_that_it_is_outside():
    # An array at a runtime offset is not listed, so the bytes can be in one.
    message = _message(
        (("left", 0, 128, 0),),
        ((5, 0, "address"),),
        _access("read", 5),
        _access("write", 6),
    )
    assert message == (
        "race; the read by warp 0 lane 3 indexes `left` (declared at kernel.py:7), "
        "bytes [0, 128); the race is outside it"
    )


@pytest.mark.parametrize(("kind", "role"), [("read", "destination"), ("write", "source")])
def test_a_copy_is_judged_by_the_operand_that_the_access_uses(kind, role):
    views = (("left", 0, 128, 0), ("right", 128, 128, 1))
    assert _message(views, ((5, 0, role),), _access(kind, 5), _access("write", 6)) == "race"


@T.function
def bulk_copy_to_a_pointer_variable(
    source: T.Tensor((8,), "float32"), out: T.Tensor((8,), "float32")
):
    """The destination names no array; the barrier operand does, and is not accessed."""
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    thread = T.cuda.thread_idx("x")
    tile = T.alloc_shared((8,), "float32", align=16)
    barrier = T.alloc_shared((1,), "uint64")
    destination: T.let = tile.ptr_to([0])
    if thread == 0:
        T.ptx.mbarrier.init.shared.b64(barrier.ptr_to([0]), 1)
        T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if thread == 0:
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(barrier.ptr_to([0]), 32)
        T.ptx["cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"](
            destination, source.ptr_to([0]), T.cast(32, "uint32"), barrier.ptr_to([0])
        )
    if thread == 32:
        out[0] = tile[0]


@T.function
def bulk_copy_past_the_end(
    offset: T.int32, source: T.Tensor((32,), "uint32"), out: T.Tensor((8,), "uint32")
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    thread = T.cuda.thread_idx("x")
    left = T.alloc_shared((32,), "uint32", align=16)
    right = T.alloc_shared((32,), "uint32", align=16)
    barrier = T.alloc_shared((1,), "uint64")
    if thread == 0:
        T.ptx.mbarrier.init.shared.b64(barrier.ptr_to([0]), 1)
        T.ptx.fence.mbarrier_init.release.cluster()
        right[0] = T.uint32(0)
    T.cuda.cta_sync()
    if thread == 0:
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(barrier.ptr_to([0]), 32)
        T.ptx["cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"](
            left.ptr_to([offset]), source.ptr_to([0]), T.cast(32, "uint32"), barrier.ptr_to([0])
        )
    if thread == 32:
        out[0] = right[0]


def test_bulk_copy_does_not_index_its_barrier():
    arrays = {"source": np.zeros(8, np.float32), "out": np.zeros(8, np.float32)}
    native = racecheck(bulk_copy_to_a_pointer_variable, arrays).to_dict()["native"]
    assert native["findings"]
    for finding in native["findings"]:
        assert "indexes" not in finding["message"]
        assert "indexed_view" not in finding["prior"]
        assert "indexed_view" not in finding["current"]


def test_bulk_copy_names_the_array_of_its_destination():
    arrays = {"source": np.zeros(32, np.uint32), "out": np.zeros(8, np.uint32)}
    native = racecheck(bulk_copy_past_the_end, {"offset": 32, **arrays}).to_dict()["native"]
    messages = [finding["message"] for finding in native["findings"]]
    assert any(
        "; the write by warp 0 lane 0 indexes `left` (declared at " in message
        and "; the race is outside it, in `right` (declared at " in message
        for message in messages
    ), messages


@T.function
def race_inside_one_array():
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((32,), "uint32", align=16)
    T.ptx["st.shared.u32"](shared.ptr_to([lane]), T.cast(T.cuda.warp_id(), "uint32"))


def test_race_inside_the_indexed_array_says_nothing_of_arrays():
    (finding, *_) = racecheck(race_inside_one_array, {}).to_dict()["native"]["findings"]
    assert "indexes" not in finding["message"]
    assert "indexed_view" not in finding["prior"]
    assert "indexed_view" not in finding["current"]


@pytest.mark.parametrize(
    "kernel", [load_past_the_end, matrix_load_past_the_end, store_before_the_start]
)
def test_in_range_index_has_no_finding(kernel):
    assert _native(kernel, 0)["findings"] == []


def test_plain_index_outside_its_array_is_out_of_bounds_and_not_a_race():
    native = _native(plain_load_past_the_end, 32)
    assert native["findings"] == []
    assert native["execution_error"]["kind"] == "oob"
