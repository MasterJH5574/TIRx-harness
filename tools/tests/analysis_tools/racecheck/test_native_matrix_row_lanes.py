"""A race on a matrix load or store names the lanes that give the row address.

Each lane passes one row address, but its register holds elements of rows that
other lanes name. Row `r` belongs to lane `r` in these kernels, so the row that
the racing access touches shows which lane's operand gave it.
"""

from __future__ import annotations

import pytest

from tirx_harness import racecheck
from tvm_tirx.script import tirx as T

_LOADS = {
    "x1": ("ldmatrix.sync.aligned.m8n8.x1.shared.b16", 1),
    "x4": ("ldmatrix.sync.aligned.m8n8.x4.shared.b16", 4),
    "x4_trans": ("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16", 4),
    "m16n16": ("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8", 4),
    "m8n16": ("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64", 4),
}
_STORES = {
    "x4": "stmatrix.sync.aligned.m8n8.x4.shared.b16",
    "x4_trans": "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
    "m16n8": "stmatrix.sync.aligned.m16n8.x4.trans.shared.b8",
}


def _load_kernel(form, row):
    mnemonic, count = _LOADS[form]

    @T.function
    def load_races_with_a_store():
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
        warp = T.cuda.warp_id()
        lane = T.cuda.lane_id()
        shared = T.alloc_shared((512,), "uint8", align=16)
        r = T.alloc_local((4,), "uint32")
        if warp == 0:
            T.ptx[mnemonic](*[r[i] for i in range(count)], shared.ptr_to([lane * 16]))
        elif lane < 16:
            shared[row * 16 + lane] = T.uint8(0)

    return load_races_with_a_store


def _store_kernel(form, row):
    mnemonic = _STORES[form]

    @T.function
    def matrix_store_races_with_a_store():
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
        warp = T.cuda.warp_id()
        lane = T.cuda.lane_id()
        shared = T.alloc_shared((512,), "uint8", align=16)
        r = T.alloc_local((4,), "uint32")
        for i in T.unroll(4):
            r[i] = T.uint32(0)
        if warp == 0:
            T.ptx[mnemonic](shared.ptr_to([lane * 16]), r[0], r[1], r[2], r[3])
        elif lane < 16:
            shared[row * 16 + lane] = T.uint8(1)

    return matrix_store_races_with_a_store


_CASES = [("load", form) for form in _LOADS] + [("store", form) for form in _STORES]


def _kernel(access, form, row):
    return (_load_kernel if access == "load" else _store_kernel)(form, row)


@pytest.mark.parametrize(("access", "form"), _CASES)
@pytest.mark.parametrize("row", [5, 18])
def test_race_names_the_lanes_that_give_the_row_address(access, form, row):
    report = racecheck(_kernel(access, form, row), {})
    findings = report.to_dict()["native"]["findings"]
    if form == "x1" and row >= 8:
        assert findings == []
        return
    assert findings, report.format()
    for finding in findings:
        sides = [finding["prior"], finding["current"]]
        (matrix,) = [side for side in sides if side["operation"]["global_warp_id"] == 0]
        (store,) = [side for side in sides if side["operation"]["global_warp_id"] == 1]
        assert row in matrix["row_address_lanes"]
        assert "row_address_lanes" not in store
        verb = "writes" if access == "store" else "receives"
        assert f"; the data warp 0 lane {matrix['lane']} {verb} is in a row" in finding["message"]
        assert finding["message"].count("whose address is the operand of") == 1


def test_race_names_only_the_lanes_that_the_form_reads():
    (finding, *_) = racecheck(_kernel("load", "x4", 18), {}).to_dict()["native"]["findings"]
    matrix = min(
        finding["prior"], finding["current"], key=lambda side: "row_address_lanes" not in side
    )
    row = matrix["lane"] // 4
    assert matrix["row_address_lanes"] == [row, 8 + row, 16 + row, 24 + row]
    assert finding["message"].endswith(
        f"is in a row whose address is the operand of lanes {row}, {8 + row}, {16 + row} or {24 + row}"
    )
