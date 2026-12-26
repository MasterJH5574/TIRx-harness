"""The new CTA-pair accumulator shape must agree with an independent matrix product."""

import numpy as np
import pytest

from tests.numsim.microtests.cases.mxf8_cta2 import make_arguments, raw_mxf8_cta2_m128, reference
from tests.numsim.microtests.harness import PairedBuffer
from tirx_harness import numsim, racecheck, synccheck


def _bindings(arguments):
    return {
        name: value.array if isinstance(value, PairedBuffer) else value
        for name, value in arguments.items()
    }


@pytest.mark.parametrize("nan_scales", (False, True), ids=("finite", "nan"))
def test_raw_mxf8_cta2_m128_checks_ownership_and_values(nan_scales, tmp_path):
    arguments = make_arguments()
    if nan_scales:
        arguments["scale_b"].fill(np.uint32(0xFFFFFFFF))
        arguments["output"].fill(0)
    bindings = _bindings(arguments)
    for checker in (synccheck, racecheck):
        checker(raw_mxf8_cta2_m128, bindings).require_clean()
    module = numsim.transpile(raw_mxf8_cta2_m128, cache_dir=tmp_path)
    result = numsim.Engine().run(module, bindings)
    np.testing.assert_array_equal(result.outputs["output"], reference(arguments))


def test_raw_mxf8_cta2_rejects_scales_that_a_partition_never_wrote():
    from tests.numsim.microtests.cases.mxf8_cta2 import _raw_mxf8_cta2_m128

    kernel = _raw_mxf8_cta2_m128.specialize(REPLICAS=1)
    for checker in (synccheck, racecheck):
        report = checker(kernel, _bindings(make_arguments()))
        assert report.verdict != "clean", report.to_dict()
        assert "uninitialized" in report.format(), report.format()


def test_raw_mxf8_cta2_uses_the_scales_that_each_cta_holds(tmp_path):
    arguments = make_arguments()
    arguments["scale_b"][1] = np.uint32(0x7F7F7F7F)
    module = numsim.transpile(raw_mxf8_cta2_m128, cache_dir=tmp_path)
    result = numsim.Engine().run(module, _bindings(arguments))
    np.testing.assert_array_equal(result.outputs["output"], reference(arguments))
