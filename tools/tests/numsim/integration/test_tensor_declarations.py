"""tvm-tirx tensor allocations and pointer-offset views."""

import pathlib

import numpy as np
import pytest

from tirx_harness import numsim
from tirx_harness.numsim.checkers import _run_racecheck, _run_synccheck
from tirx_harness.numsim.errors import MisalignedViewError, UnsupportedTIRxError
from tvm_tirx.ir import PtrType
from tvm_tirx.script import tirx as T
from tvm_tirx.tirx.layout import Axis, S, TileLayout


@T.function
def pool_views(source: T.Tensor((64,), "float32"), output: T.Tensor((64,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64, dynamic_smem_bytes=512))
    tid = T.cuda.thread_idx("x")
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    first = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=PtrType("float32", "shared.dyn")),
        ty_args=[T.Tensor((64,), "float32", scope="shared.dyn")],
    )
    second = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 256, ty=PtrType("float32", "shared.dyn")),
        ty_args=[T.Tensor((64,), "float32", scope="shared.dyn")],
    )
    first[tid] = source[tid]
    second[tid] = source[tid] * T.float32(2)
    T.cuda.cta_sync()
    output[tid] = first[63 - tid] + second[tid]


def test_pool_views_start_at_their_byte_offsets(tmp_path):
    source = np.arange(64, dtype=np.float32)
    module = numsim.transpile(pool_views, cache_dir=tmp_path)
    result = numsim.Engine().run(
        module,
        {"source": source, "output": np.zeros(64, dtype=np.float32)},
        outputs=("output",),
    )
    np.testing.assert_array_equal(result.outputs["output"], source[::-1] + 2 * source)


@T.function
def misaligned_view(output: T.Tensor((32,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=256))
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    view = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 2, ty=PtrType("float32", "shared.dyn")),
        ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
    )
    view[lane] = T.float32(1)
    output[lane] = view[lane]


def _line_of(text):
    lines = pathlib.Path(__file__).read_text().splitlines()
    return next(number for number, line in enumerate(lines, start=1) if text in line)


def test_a_misaligned_view_names_its_tensor_line_and_offset(tmp_path):
    with pytest.raises(MisalignedViewError) as raised:
        numsim.transpile(misaligned_view, cache_dir=tmp_path)
    message = str(raised.value)
    line = _line_of("view = T.decl_tensor(")
    assert message.startswith("misaligned tensor: 'view', declared at ")
    assert f"test_tensor_declarations.py:{line}:" in message
    assert "byte offset 2 of its storage, which is not a multiple of the 4-byte element" in message
    assert "does not yet support" not in message


@pytest.mark.parametrize("run", [_run_synccheck, _run_racecheck])
def test_checkers_report_a_misaligned_view_without_a_verdict(run):
    report = run(misaligned_view, inputs={"output": np.zeros(32, dtype=np.float32)})
    assert report.verdict == "incomplete"
    (finding,) = report.findings
    assert finding.message.startswith("misaligned tensor: 'view', declared at ")
    span = finding.details["source_anchor"]["source_span"]
    assert span["line"] == _line_of("view = T.decl_tensor(")


@T.function
def misaligned_view_sharing_a_name(output: T.Tensor((32,), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=1024))
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    if lane < 16:
        same = T.decl_tensor(  # aligned
            T.ptr_byte_offset(pool.data, 0, ty=PtrType("int64", "shared.dyn")),
            ty_args=[T.Tensor((32,), "int64", scope="shared.dyn")],
        )
        same[lane] = T.int64(1)
    else:
        same = T.decl_tensor(  # misaligned
            T.ptr_byte_offset(pool.data, 260, ty=PtrType("int64", "shared.dyn")),
            ty_args=[T.Tensor((32,), "int64", scope="shared.dyn")],
        )
        same[lane] = T.int64(2)
    output[lane] = T.int64(0)


def test_a_misaligned_view_is_located_by_its_declaration_not_its_name(tmp_path):
    with pytest.raises(MisalignedViewError, match="byte offset 260 .* 8-byte element") as raised:
        numsim.transpile(misaligned_view_sharing_a_name, cache_dir=tmp_path)
    assert f"test_tensor_declarations.py:{_line_of('decl_tensor(  # misaligned')}:" in str(
        raised.value
    )


_TMEM_LAYOUT = TileLayout(S[(128, 4) : (1 @ Axis.get("TLane"), 1 @ Axis.get("TCol"))])


@T.function
def tmem_from_alloc_tensor(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    tmem = T.alloc_tensor(ty_args=[T.Tensor((128, 4), "uint32", scope="tmem", layout=_TMEM_LAYOUT)])
    output[lane] = tmem[lane, 0]


@T.function
def tmem_from_tmem_helper(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    tmem = T.tmem((128, 4), "uint32", allocated_addr=0, layout=_TMEM_LAYOUT)
    output[lane] = tmem[lane, 0]


@T.function
def tmem_from_decl_tmem(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    tmem = T.cuda.decl_tmem(
        T.uint32(0),
        ty_args=[T.Tensor((128, 4), "uint32", scope="tmem", layout=_TMEM_LAYOUT)],
    )
    output[lane] = tmem[lane, 0]


@pytest.mark.parametrize(
    "kernel", [tmem_from_alloc_tensor, tmem_from_tmem_helper, tmem_from_decl_tmem]
)
def test_declared_tmem_buffers_are_rejected(kernel, tmp_path):
    with pytest.raises(UnsupportedTIRxError, match=r'does not support scope="tmem" buffers'):
        numsim.transpile(kernel, cache_dir=tmp_path)
