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
