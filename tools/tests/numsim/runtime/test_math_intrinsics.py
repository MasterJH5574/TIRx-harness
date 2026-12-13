from __future__ import annotations

import math

import numpy as np

from tirx_harness import numsim
from tvm_tirx.script import tirx as T


@T.function
def math_intrinsics(
    source: T.Tensor((32,), "float32"),
    output: T.Tensor((32, 5), "float32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    value: T.float32 = source[lane]
    output[lane, 0] = T.exp2(value)
    output[lane, 1] = T.sqrt(value)
    output[lane, 2] = T.tanh(value)
    output[lane, 3] = T.pow(value, T.float32(1.5))
    output[lane, 4] = T.erf(value)


def test_math_intrinsics_match_float32_semantics(tmp_path):
    source = np.linspace(0.0, 8.0, 32, dtype=np.float32)
    output = np.zeros((32, 5), dtype=np.float32)
    expected = np.stack(
        (
            np.exp2(source),
            np.sqrt(source),
            np.tanh(source),
            np.power(source, np.float32(1.5)),
            np.array([math.erf(float(x)) for x in source], dtype=np.float32),
        ),
        axis=1,
    )

    module = numsim.transpile(math_intrinsics, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"source": source, "output": output})

    np.testing.assert_allclose(result.outputs["output"], expected, rtol=2e-6, atol=2e-6)
    for spelling in (".exp2()", ".sqrt()", ".tanh()", ".powf(", "prim_erf_f32("):
        assert spelling in module.rust_source


@T.function
def count_leading_zeros(
    words: T.Tensor((32,), "uint32"),
    signed: T.Tensor((32,), "int32"),
    output: T.Tensor((32, 2), "int32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    output[lane, 0] = T.clz(words[lane])
    output[lane, 1] = T.clz(signed[lane])


def _clz32(value: int) -> int:
    return 32 - (value & 0xFFFFFFFF).bit_length()


def test_clz_counts_leading_zero_bits_as_cuda_clz(tmp_path):
    words = np.array([0, 1, 0x80000000, 0xFFFFFFFF] + [1 << k for k in range(28)], dtype=np.uint32)
    signed = words.view(np.int32).copy()
    output = np.zeros((32, 2), dtype=np.int32)

    module = numsim.transpile(count_leading_zeros, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"words": words, "signed": signed, "output": output})

    expected = np.array([_clz32(int(word)) for word in words], dtype=np.int32)
    np.testing.assert_array_equal(result.outputs["output"][:, 0], expected)
    np.testing.assert_array_equal(result.outputs["output"][:, 1], expected)
    assert ".leading_zeros()" in module.rust_source


@T.function
def count_leading_zeros_64(words: T.Tensor((32,), "uint64"), output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    output[lane] = T.clz(words[lane])


def test_clz_of_a_64_bit_word_counts_its_64_bits_as_cuda_clzll(tmp_path):
    words = np.array([0, 1, 1 << 63, (1 << 64) - 1, 1 << 32, (1 << 32) - 1] + [1 << (2 * k + 1) for k in range(26)],
                     dtype=np.uint64)
    output = np.zeros(32, dtype=np.int32)

    module = numsim.transpile(count_leading_zeros_64, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"words": words, "output": output})

    expected = np.array([64 - int(word).bit_length() for word in words], dtype=np.int32)
    np.testing.assert_array_equal(result.outputs["output"], expected)
    assert "as u64).leading_zeros()" in module.rust_source


@T.function
def clz_indexed_store(words: T.Tensor((32,), "uint32"), output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    # clz of a zero word is 32: one past the end of output.
    output[T.clz(words[lane])] = lane


def test_clz_index_past_the_buffer_is_an_out_of_bounds_error():
    from tirx_harness import racecheck, synccheck

    # Lane l's word has its top set bit at 31 - l, so lane l stores output[l].
    words = np.array([1 << (31 - lane) for lane in range(32)], dtype=np.uint32)
    for checker in (synccheck, racecheck):
        checker(clz_indexed_store, {"words": words, "output": np.zeros(32, np.int32)}).require_clean()
        seeded = words.copy()
        seeded[5] = 0
        report = checker(clz_indexed_store, {"words": seeded, "output": np.zeros(32, np.int32)})
        assert report.verdict == "error", report.format()
        assert "oob" in {finding.kind for finding in report.findings}, report.format()
