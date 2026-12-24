"""An instruction descriptor takes the dtype names TIRx takes (``PTXDTypeFromString``)."""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import numsim
from tvm_tirx.script import tirx as T


def _dense(a_dtype: str, b_dtype: str, d_dtype: str = "float32"):
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((1,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=1))
    desc = T.alloc_local((1,), "uint32")
    T.cuda.tcgen05.encode_instr_descriptor(
        T.address_of(desc[0]), d_dtype="{d_dtype}", a_dtype="{a_dtype}", b_dtype="{b_dtype}",
        M=128, N=128, K=32, trans_a=False, trans_b=False, n_cta_groups=1)
    output[0] = desc[0]
""",
        {"T": T},
    )


def _scaled(ab_dtype: str, sfa_dtype: str, sfb_dtype: str):
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((1,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=1))
    desc = T.alloc_local((1,), "uint32")
    T.cuda.tcgen05.encode_instr_descriptor_block_scaled(
        T.address_of(desc[0]), d_dtype="float32", a_dtype="{ab_dtype}", b_dtype="{ab_dtype}",
        sfa_dtype="{sfa_dtype}", sfb_dtype="{sfb_dtype}",
        M=128, N=128, K=64, trans_a=False, trans_b=False)
    output[0] = desc[0]
""",
        {"T": T},
    )


def _word(function, cache) -> int:
    module = numsim.transpile(function, cache_dir=cache)
    result = numsim.Engine().run(module, {"output": np.zeros(1, dtype=np.uint32)})
    return int(result.outputs["output"][0])


@pytest.mark.parametrize("name", ["e4m3", ".e4m3", "float8_e4m3b11fnuz"])
def test_an_e4m3_spelling_encodes_the_same_word(name, tmp_path) -> None:
    assert _word(_dense(name, name), tmp_path) == _word(
        _dense("float8_e4m3fn", "float8_e4m3fn"), tmp_path
    )


@pytest.mark.parametrize("name", ["e5m2", ".e5m2", "float8_e5m2fn", "float8_e5m2fnuz"])
def test_an_e5m2_spelling_encodes_the_same_word(name, tmp_path) -> None:
    word = _word(_dense(name, "e4m3", ".f32"), tmp_path)
    assert word == _word(_dense("float8_e5m2", "float8_e4m3fn"), tmp_path)
    assert word != _word(_dense("float8_e4m3fn", "float8_e4m3fn"), tmp_path)


@pytest.mark.parametrize("name", ["E4M3", "fp8_e4m3", "float8_e4m3", "e4m3fn"])
def test_a_name_tirx_refuses_is_refused(name, tmp_path) -> None:
    with pytest.raises(Exception, match="invalid dtype combination"):
        _word(_dense(name, name), tmp_path)


@pytest.mark.parametrize(
    "names, same_as",
    [
        (("e2m1", "e4m3", "e4m3"), ("float4_e2m1fn", "float8_e4m3fn", "float8_e4m3fn")),
        (("e2m1", "e4m3", "float8_e4m3fnuz"), ("float4_e2m1fn", "float8_e4m3fn", "float8_e4m3fn")),
        ((".e2m1", "ue8m0", ".ue8m0"), ("float4_e2m1fn", "float8_e8m0fnu", "float8_e8m0fnu")),
    ],
)
def test_block_scaled_names_encode_the_same_word(names, same_as, tmp_path) -> None:
    assert _word(_scaled(*names), tmp_path) == _word(_scaled(*same_as), tmp_path)


def test_scale_factors_of_two_formats_are_refused(tmp_path) -> None:
    with pytest.raises(Exception, match="invalid dtype combination"):
        _word(_scaled("e2m1", "e4m3", "ue8m0"), tmp_path)
