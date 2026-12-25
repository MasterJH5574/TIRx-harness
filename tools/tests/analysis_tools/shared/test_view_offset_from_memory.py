"""A view keeps the offset it was declared with.

The offset of ``T.decl_tensor(T.ptr_byte_offset(pool.data, stage[0] * 128))`` is
evaluated once, at the declaration, as in the CUDA code TIRx generates. Changing
``stage[0]`` afterwards does not move the view.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tirx_harness.numsim import Engine, transpile
from tvm_tirx.script import tirx as T

HALF = """T.decl_tensor(
    T.ptr_byte_offset({parent}.data, {offset}, ty=T.Ptr("float32", "shared.dyn")),
    ty_args=[T.Tensor(({count},), "float32", scope="shared.dyn")],
)"""


def _half(offset: str, parent: str = "pool", count: int = 32) -> str:
    return HALF.format(offset=offset, parent=parent, count=count)


def _kernel(body: str):
    lines = "\n".join(f"    {line}" for line in body.strip().splitlines())
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(source: T.Tensor((64,), "float32"), output: T.Tensor((64,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=256))
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    stage = T.alloc_local((1,), "int32")
    stage[0] = 0
{lines}
""",
        {"T": T},
    )


def _inputs():
    return {
        "source": np.arange(1, 65, dtype=np.float32),
        "output": np.zeros(64, dtype=np.float32),
    }


def _assert_only_the_alias_advisory(report) -> None:
    # Reading as `low` what was written as `c` is worth a review, at a fixed offset too.
    assert {finding.kind for finding in report.findings} <= {"alias_stale_read"}


WRITES = {
    "index": "c[lane] = source[lane]",
    "ptr_to": "T.ptx.st.shared.f32(c.ptr_to([lane]), source[lane])",
    "data": "T.ptx.st.shared.f32(\n"
    '    T.ptr_byte_offset(c.data, lane * 4, ty=T.Ptr("float32", "shared.dyn")), source[lane]\n)',
}


@pytest.mark.parametrize("write", WRITES.values(), ids=WRITES)
@pytest.mark.parametrize("offset", ["stage[0] * 128", "(stage[0] + lane // 32) * 128"])
def test_a_view_does_not_follow_the_variable_of_its_offset(write, offset, tmp_path) -> None:
    function = _kernel(
        f"""
low = {_half("0")}
high = {_half("128")}
c = {_half(offset)}
stage[0] = 1 - stage[0]
{write}
high[lane] = source[32 + lane]
T.cuda.cta_sync()
output[lane] = low[lane]
output[32 + lane] = high[lane]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    _assert_only_the_alias_advisory(racecheck(function, _inputs()))
    assert synccheck(function, _inputs()).verdict == "clean"


@pytest.mark.parametrize("write", WRITES.values(), ids=WRITES)
def test_a_race_in_a_view_is_found_after_its_variable_changed(write) -> None:
    # `c` is `low`: lane i writes c[i] and low[i + 1].
    report = racecheck(
        _kernel(
            f"""
low = {_half("0")}
c = {_half("stage[0] * 128")}
stage[0] = 1 - stage[0]
{write}
low[(lane + 1) % 32] = source[32 + lane]
T.cuda.cta_sync()
output[lane] = low[lane]
"""
        ),
        _inputs(),
    )
    assert report.verdict == "error"
    assert "data_race" in {finding.kind for finding in report.findings}


def test_a_view_of_such_a_view_starts_at_the_kept_offset(tmp_path) -> None:
    # c is bytes 0..128, d its upper half, both declared around changes of `stage`.
    function = _kernel(
        f"""
low = {_half("0")}
c = {_half("stage[0] * 128")}
stage[0] = 1 - stage[0]
d = {_half("stage[0] * 64", parent="c", count=16)}
stage[0] = 0
low[lane] = source[lane]
T.cuda.cta_sync()
output[lane] = d[lane % 16]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    upper = _inputs()["source"][16:32]
    np.testing.assert_array_equal(result.outputs["output"][:32], np.concatenate([upper, upper]))


def test_each_loop_iteration_declares_its_view_anew(tmp_path) -> None:
    function = _kernel(
        f"""
low = {_half("0")}
high = {_half("128")}
for step in T.serial(2):
    c = {_half("stage[0] * 128").replace(chr(10), chr(10) + "    ")}
    stage[0] = 1 - stage[0]
    c[lane] = source[step * 32 + lane]
T.cuda.cta_sync()
output[lane] = low[lane]
output[32 + lane] = high[lane]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    _assert_only_the_alias_advisory(racecheck(function, _inputs()))


def test_a_view_declared_in_a_branch_keeps_its_offset(tmp_path) -> None:
    function = _kernel(
        f"""
low = {_half("0")}
low[lane] = T.float32(0)
T.cuda.cta_sync()
if lane < 16:
    c = {_half("stage[0] * 128").replace(chr(10), chr(10) + "    ")}
    stage[0] = 1 - stage[0]
    c[lane] = source[lane]
T.cuda.cta_sync()
output[lane] = low[lane]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"][:16], _inputs()["source"][:16])
    np.testing.assert_array_equal(result.outputs["output"][16:32], np.zeros(16))
    _assert_only_the_alias_advisory(racecheck(function, _inputs()))


def test_a_narrow_offset_is_computed_as_an_int(tmp_path) -> None:
    # 2 * 64 is 128 in C and -128 in int8.
    function = _kernel(
        f"""
high = {_half("128")}
small = T.alloc_local((1,), "int8")
small[0] = T.int8(2)
c = {_half("small[0] * 64")}
small[0] = T.int8(0)
c[lane] = source[lane]
T.cuda.cta_sync()
output[lane] = high[lane]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"][:32], _inputs()["source"][:32])


def test_a_loaded_offset_adds_to_a_fixed_one(tmp_path) -> None:
    function = _kernel(
        f"""
upper = {_half("64", count=48)}
stage[0] = 1
c = {_half("stage[0] * 64", parent="upper")}
stage[0] = 0
high = {_half("128")}
c[lane] = source[lane]
T.cuda.cta_sync()
output[lane] = high[lane]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"][:32], _inputs()["source"][:32])
