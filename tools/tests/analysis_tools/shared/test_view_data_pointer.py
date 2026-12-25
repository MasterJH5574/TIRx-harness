"""``view.data`` points at the view, not at the storage it is cut from.

TIRx lowers ``view.data`` to the pointer the view was declared with, so two
arrays of one shared-memory pool have different ``.data``. An access through it
must read, write and be checked at the same bytes as ``view.ptr_to([0])``.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tirx_harness.numsim import Engine, transpile
from tvm_tirx.script import tirx as T

# Two pool arrays of 32 float32: `a` at byte 0 and `b` at byte 128.
POOL = """
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    a = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
    )
    b = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {start}, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
    )
"""


def _kernel(body: str, start: str = "128"):
    lines = "\n".join(f"    {line}" for line in body.strip().splitlines())
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(n: T.int32, source: T.Tensor((64,), "float32"), output: T.Tensor((64,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=256))
    lane = T.cuda.lane_id()
{POOL.format(start=start)}
{lines}
""",
        {"T": T},
    )


def _st(view: str, index: str, value: str) -> str:
    """Store ``value`` in ``view[index]`` through ``view.data``."""
    in_global = view in ("output", "tail")
    scope, space = ("global", "global_") if in_global else ("shared.dyn", "shared")
    pointer = f'T.ptr_byte_offset({view}.data, ({index}) * 4, ty=T.Ptr("float32", "{scope}"))'
    return f"T.ptx.st.{space}.f32({pointer}, {value})"


def _inputs():
    return {
        "n": 4,
        "source": np.arange(1, 65, dtype=np.float32),
        "output": np.zeros(64, dtype=np.float32),
    }


# Different lanes write a[i] and b[i]: one byte range only if `.data` loses the view's start.
SEPARATE = f"""
{_st("a", "lane", "source[lane]")}
{_st("b", "31 - lane", "source[32 + lane]")}
T.cuda.cta_sync()
output[lane] = a[lane]
output[32 + lane] = b[31 - lane]
"""

# Lane i writes b[i] and, through `.data`, b[i + 1]: a race inside b.
HIDDEN_RACE = f"""
b[lane] = source[lane]
{_st("b", "(lane + 1) % 32", "source[32 + lane]")}
T.cuda.cta_sync()
output[lane] = b[lane]
"""


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_two_pool_arrays_written_through_data_keep_their_values(start, tmp_path) -> None:
    module = transpile(_kernel(SEPARATE, start), cache_dir=tmp_path)
    result = Engine().run(module, _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])


@pytest.mark.parametrize("start", ["128", "n * 32"])
@pytest.mark.parametrize("checker", [racecheck, synccheck])
def test_two_pool_arrays_written_through_data_do_not_overlap(checker, start) -> None:
    assert checker(_kernel(SEPARATE, start), _inputs()).verdict == "clean"


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_a_race_through_data_of_an_offset_view_is_found(start) -> None:
    report = racecheck(_kernel(HIDDEN_RACE, start), _inputs())
    assert report.verdict == "error"
    assert {finding.kind for finding in report.findings} == {"data_race"}
    # b starts at byte 128: every overlap lies inside it.
    for finding in report.findings:
        assert 128 <= finding.details["overlap"]["byte_offset"] < 256


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_an_element_pointer_reaches_a_view_beside_one_of_its_size(start, tmp_path) -> None:
    function = _kernel(
        """
a[lane] = source[lane]
T.ptx.st.shared.f32(b.ptr_to([31 - lane]), source[32 + lane])
T.cuda.cta_sync()
output[lane] = a[lane]
output[32 + lane] = b[31 - lane]
""",
        start,
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    assert racecheck(function, _inputs()).verdict == "clean"


def test_data_of_a_view_of_a_parameter_starts_at_the_view(tmp_path) -> None:
    function = _kernel(
        f"""
tail = T.decl_tensor(
    T.ptr_byte_offset(output.data, 128, ty=T.Ptr("float32", "global")),
    ty_args=[T.Tensor((32,), "float32", scope="global")],
)
{_st("output", "lane", "source[lane]")}
{_st("tail", "31 - lane", "source[63 - lane]")}
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    assert racecheck(function, _inputs()).verdict == "clean"


def test_barriers_addressed_through_data_are_separate() -> None:
    # One arrival completes `ready`; `full` needs two. Both start at their own 8 bytes.
    function = tvm_tirx.script.from_source(
        """@T.function
def kernel(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=16))
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    ready = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint64", scope="shared.dyn")],
    )
    full = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 8, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint64", scope="shared.dyn")],
    )
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(ready.data, 1)
        T.ptx.mbarrier.init.shared.b64(full.data, 2)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if lane == 0:
        T.ptx.mbarrier.arrive.shared.b64(full.data)
        T.ptx.mbarrier.arrive.shared.b64(full.data)
        T.ptx.mbarrier.arrive.shared.b64(ready.data)
    T.cuda.warp_sync()
    T.cuda.mbarrier_wait(ready.ptr_to([0]), 0)
    T.cuda.mbarrier_wait(full.ptr_to([0]), 0)
    output[lane] = 1
""",
        {"T": T},
    )
    inputs = {"output": np.zeros(32, dtype=np.int32)}
    assert synccheck(function, inputs).verdict == "clean"
    assert racecheck(function, inputs).verdict == "clean"
