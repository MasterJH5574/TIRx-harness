"""A race through a pointer outside its array names both arrays.

`left` and `right` are neighbours in shared memory, so a pointer past the end of
`left`, or before the start of `right`, reaches the other array.
"""

from __future__ import annotations

from types import SimpleNamespace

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
    start, end = finding["overlap"]["byte_offset"], finding["overlap"]["byte_end"]
    message = finding["message"]
    assert (
        f"; the read by warp 0 lane {sides['read']['lane']} indexes `left` (declared at " in message
    )
    assert (
        f"which is bytes [0, 128), but bytes [{start}, {end}) are outside it, "
        "in `right` (declared at "
    ) in message
    assert message.count("are outside it") == 1


def test_race_names_the_array_before_the_one_indexed():
    (finding, *_) = _native(store_before_the_start, 32)["findings"]
    message = finding["message"]
    assert "; the write by warp 1 lane " in message
    assert " indexes `right` (declared at " in message
    assert "which is bytes [128, 256), but bytes [" in message
    assert " are outside it, in `left` (declared at " in message


def test_equally_named_arrays_are_told_apart_by_their_lines():
    def entry(line):
        return SimpleNamespace(span=SourceSpan("/w/kernel.py", line, 1, line, 2))

    kernel = SimpleNamespace(
        source_map=[entry(7), entry(8)],
        shared_views=(("v", 0, 128, 0), ("v", 128, 128, 1)),
        shared_accesses=((5, 0), (6, 1)),
    )

    def access(kind, op_id):
        operation = {"kernel_index": 0, "global_warp_id": 0, "source_op_id": op_id}
        return {"space": "shared", "access_kind": kind, "lane": 3, "operation": operation}

    details = {
        "kind": "data_race",
        "message": "race",
        "prior": access("read", 5),
        "current": access("write", 6),
        "overlap": {"byte_offset": 128, "byte_end": 132},
    }
    _name_index_outside_view(details, [kernel])
    assert details["message"] == (
        "race; the read by warp 0 lane 3 indexes the array declared at kernel.py:7, "
        "which is bytes [0, 128), but bytes [128, 132) are outside it, "
        "in the array declared at kernel.py:8"
    )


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
