"""An accumulator reads the block scales in its own 32 lanes and no others."""

import numpy as np
import pytest

from tests.numsim.microtests.cases.block_scale_cells import (
    CASES,
    KERNELS,
    expected,
    make_arguments,
    make_kernel,
)
from tests.numsim.support.execution import run_checked
from tirx_harness import numsim, racecheck, synccheck


@pytest.mark.parametrize("shape", KERNELS, ids=lambda shape: "-".join(map(str, shape)))
def test_every_accumulator_reads_the_scales_that_the_b200_reads(shape, tmp_path):
    kernel = make_kernel(*shape)
    for checker in (synccheck, racecheck):
        checker(kernel, make_arguments(*shape, "nan_A")).require_clean()
    module = numsim.transpile(kernel, cache_dir=tmp_path)
    for case in CASES:
        result = numsim.Engine().run(module, make_arguments(*shape, case))
        np.testing.assert_array_equal(
            result.outputs["out"], expected(*shape, case), err_msg=case, strict=True
        )


@pytest.mark.parametrize("kind", ("fp8", "fp4"))
def test_only_the_scales_that_are_read_must_be_written(kind, tmp_path):
    shape = (kind, 1, 128, 128)
    arguments = make_arguments(*shape, "group_A")
    result = run_checked(make_kernel(*shape, sfa_columns="read"), arguments, cache_dir=tmp_path)
    np.testing.assert_array_equal(result.outputs["out"], expected(*shape, "group_A"))

    kernel = make_kernel(*shape, sfa_columns="unread")
    for checker in (synccheck, racecheck):
        report = checker(kernel, arguments)
        assert report.verdict != "clean", report.format()
        assert "uninitialized" in report.format(), report.format()
