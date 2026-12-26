"""A vector load needs its whole width as alignment, as a scalar load needs its own."""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tirx_harness.numsim.errors import NumSimExecutionError
from tvm_tirx.script import tirx as T


def _kernel(load: str, *, registers: int = 8, dtype: str = "float32"):
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(source: T.Tensor((512,), "{dtype}"), output: T.Tensor((32, 8), "{dtype}")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    slot = T.alloc_shared((512,), "{dtype}")
    r = T.alloc_local((8,), "{dtype}")
    for i in T.unroll(8):
        r[i] = T.{dtype}(0)
    for i in T.serial(16):
        slot[lane * 16 + i] = source[lane * 16 + i]
    T.cuda.cta_sync()
    {load}
    for i in T.unroll({registers}):
        output[lane, i] = r[i]
""",
        {"T": T},
    )


def _inputs(dtype: str = "float32") -> dict:
    return {
        "source": np.arange(512, dtype=dtype),
        "output": np.zeros((32, 8), dtype=dtype),
    }


def _load(space: str, index: str, width: int = 4, dtype: str = "f32") -> str:
    buffer = "source" if space == "global_" else "slot"
    registers = ", ".join(f"r[{i}]" for i in range(width))
    vector = f"v{width}." if width > 1 else ""
    return f"T.ptx.ld.{space}.{vector}{dtype}({registers}, {buffer}.ptr_to([{index}]))"


MISALIGNED = [
    (_load("shared", "lane * 16 + 2"), "float32", 16),
    (_load("global_", "lane * 16 + 2"), "float32", 16),
    (_load("global_", "lane * 16 + 1", 2), "float32", 8),
    (_load("global_", "lane * 8 + 4", 8, "b32"), "uint32", 32),
    (_load("shared", "lane * 16 + 1", 2, "f64"), "float64", 16),
    # One lane is enough.
    (_load("shared", "lane * 16 + lane // 31"), "float32", 16),
]


@pytest.mark.parametrize("load, dtype, width", MISALIGNED)
def test_a_misaligned_vector_load_is_an_error(load, dtype, width, tmp_path) -> None:
    module = numsim.transpile(_kernel(load, dtype=dtype), cache_dir=tmp_path)
    with pytest.raises(
        NumSimExecutionError, match=f"load requires {width}-byte alignment on lane"
    ) as stopped:
        numsim.Engine().run(module, _inputs(dtype))
    details = stopped.value.finding["details"]
    assert details["error_type"] == "misaligned_load"
    assert details["reason"].endswith(f"load requires {width}-byte alignment")
    assert details["subject"] == {"operand": "address"}
    assert "T.ptx.ld(" in details["operation"]["source"]["source_text"]


@T.function
def misaligned_scalar_load(source: T.Tensor((256,), "uint8"), output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    r = T.alloc_local((1,), "uint32")
    T.ptx.ld.global_.b32(r[0], T.address_of(source[lane * 4 + 2]))
    output[lane] = r[0]


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_the_checkers_report_it_as_they_report_a_scalar_load(checker) -> None:
    bytes_in = {"source": np.zeros(256, np.uint8), "output": np.zeros(32, np.uint32)}
    reports = [
        checker(misaligned_scalar_load, bytes_in).to_dict(),
        checker(_kernel(_load("global_", "lane * 16 + 2")), _inputs()).to_dict(),
    ]
    scalar, vector = (report["findings"] for report in reports)
    assert reports[0]["verdict"] == reports[1]["verdict"] == "error"
    assert [f["kind"] for f in scalar] == [f["kind"] for f in vector] == ["engine_error"]
    end = "kind:load active_mask:0xffffffff: load requires {}-byte alignment on lane 0"
    assert scalar[0]["message"].endswith(end.format(4))
    assert vector[0]["message"].endswith(end.format(16))
    details = vector[0]["details"]
    assert (details["error_type"], details["lane"]) == ("misaligned_load", 0)
    assert details["operation"] is not None


ALIGNED = [
    (_load("shared", "lane * 16 + 4"), "float32", 4, 4),
    (_load("global_", "lane * 16 + 12"), "float32", 12, 4),
    (_load("global_", "lane * 16 + 6", 2), "float32", 6, 2),
    (_load("global_", "lane * 16 + 8", 8, "b32"), "uint32", 8, 8),
    (_load("shared", "lane * 16 + 2", 2, "f64"), "float64", 2, 2),
]


@pytest.mark.parametrize("load, dtype, first, width", ALIGNED)
def test_an_aligned_vector_load_reads_its_elements(load, dtype, first, width, tmp_path) -> None:
    kernel = _kernel(load, dtype=dtype, registers=width)
    result = numsim.Engine().run(numsim.transpile(kernel, cache_dir=tmp_path), _inputs(dtype))
    expected = _inputs(dtype)["source"].reshape(32, 16)[:, first : first + width]
    np.testing.assert_array_equal(result.outputs["output"][:, :width], expected)


def test_a_lane_that_does_not_load_needs_no_alignment(tmp_path) -> None:
    load = f"if lane % 2 == 0:\n        {_load('shared', 'lane * 16 + (lane % 2) * 2')}"
    result = numsim.Engine().run(numsim.transpile(_kernel(load), cache_dir=tmp_path), _inputs())
    np.testing.assert_array_equal(result.outputs["output"][0, :4], np.arange(4))
    for checker in (synccheck, racecheck):
        checker(_kernel(load), _inputs()).require_clean()
