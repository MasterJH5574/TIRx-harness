"""Racecheck of ldmatrix forms whose matrices address one shared row twice.

With row address `lane % 16 + 8 * (lane // 16)`, lanes 8-15 and 16-23 both
name rows 8-15: matrices 1 and 2 load the same bytes, so every lane receives
them twice. That is a valid load, not an invalid footprint.
"""

from __future__ import annotations

import pytest

from tirx_harness import racecheck, synccheck
from tvm_tirx.script import tirx as T


@T.function
def ldmatrix_x4_repeated_rows():
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((512,), "uint8", align=16)
    fragments = T.alloc_local((4,), "uint32")
    for byte in T.unroll(16):
        shared[lane * 16 + byte] = T.cast(lane * 16 + byte, "uint8")
    T.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
        fragments[0],
        fragments[1],
        fragments[2],
        fragments[3],
        shared.ptr_to([(lane % 16 + 8 * (lane // 16)) * 16]),
    )


@T.function
def ldmatrix_x4_trans_repeated_rows():
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((512,), "uint8", align=16)
    fragments = T.alloc_local((4,), "uint32")
    for byte in T.unroll(16):
        shared[lane * 16 + byte] = T.cast(lane * 16 + byte, "uint8")
    T.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
        fragments[0],
        fragments[1],
        fragments[2],
        fragments[3],
        shared.ptr_to([(lane % 16 + 8 * (lane // 16)) * 16]),
    )


@T.function
def ldmatrix_x4_repeated_row_races_with_a_write():
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((512,), "uint8", align=16)
    fragments = T.alloc_local((4,), "uint32")
    if warp == 0:
        for byte in T.unroll(16):
            shared[lane * 16 + byte] = T.cast(lane * 16 + byte, "uint8")
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
            fragments[0],
            fragments[1],
            fragments[2],
            fragments[3],
            shared.ptr_to([(lane % 16 + 8 * (lane // 16)) * 16]),
        )
    elif lane < 16:
        # Row 8 is read only through the repeated matrices 1 and 2.
        shared[128 + lane] = T.uint8(0)


@pytest.mark.parametrize(
    "kernel", [ldmatrix_x4_repeated_rows, ldmatrix_x4_trans_repeated_rows]
)
def test_ldmatrix_reading_one_row_through_two_matrices_is_clean(kernel):
    for checker in (synccheck, racecheck):
        report = checker(kernel, {})
        report.require_clean()
        assert report.to_dict()["native"]["incomplete"] == []


def test_ldmatrix_repeated_row_still_races_with_an_unordered_write():
    # Positive control: the repeated row is still part of the load's footprint.
    report = racecheck(ldmatrix_x4_repeated_row_races_with_a_write, {})
    assert report.verdict == "error", report.format()
    native = report.to_dict()["native"]
    assert native["incomplete"] == []
    assert native["findings"]
    for finding in native["findings"]:
        assert finding["access_pair"] in ("read_write", "write_read"), finding
        assert finding["prior"]["space"] == finding["current"]["space"] == "shared"
        warps = {
            finding["prior"]["operation"]["global_warp_id"],
            finding["current"]["operation"]["global_warp_id"],
        }
        assert warps == {0, 1}
