"""One native emission rendered for both analysis checkers.

A compile for one analysis checker also returns the other checker's module
(``sibling_checker``), which the compile cache stores as that checker's entry.
These tests pin that the sibling is byte-for-byte the module a separate compile
for that checker produces, including when split helpers (sync, async, branch
and loop-body helpers with captured arguments and suspend points) are forced
everywhere, and that the request's own module and manifest are unchanged.
"""

from __future__ import annotations

import pytest

from tests.numsim.support import kernels
from tirx_harness.numsim.transpiler import suspend_scaffold
from tirx_harness.numsim.transpiler.artifact_template import compile_native_module
from tirx_harness.numsim.transpiler.frontend import source_kernels
from tirx_harness.numsim.transpiler.host_prelude import normalize_transpile_source

_KERNELS = (
    "lane_add",
    "matrix_add_2d",
    "divergent_loop_control",
    "divergent_while_control",
    "mbarrier_wait_after_full_warp_continue",
    "bar_sync_after_full_warp_continue",
    "cta_sync_after_full_warp_continue",
    "dynamic_for_after_full_warp_continue",
    "mbarrier_phase_reuse",
    "nested_mask_parent_scope",
    "scalar_expression_mix",
    "elect_sync_integer_branch",
    "shared_alias_per_cta",
    "local_array_per_lane",
    "tcgen_commit_mbarrier",
)


def _force_splits(monkeypatch) -> None:
    """Every size threshold at its smallest, so every split the scaffold can make is made."""

    for name in suspend_scaffold.SPLIT_THRESHOLD_NAMES:
        if name.endswith("_LINES"):
            monkeypatch.setattr(suspend_scaffold, name, 1)


def _compiled(funcs, checker, sibling=None):
    modes = {} if sibling is None else {"sibling_checker": sibling}
    return compile_native_module(funcs, analysis_capable=True, analysis_checker=checker, **modes)


@pytest.mark.parametrize("forced", [False, True], ids=["default", "forced-splits"])
@pytest.mark.parametrize("name", _KERNELS)
def test_sibling_module_is_the_separately_compiled_module(monkeypatch, name, forced):
    if forced:
        _force_splits(monkeypatch)
    funcs = source_kernels(normalize_transpile_source(getattr(kernels, name)))
    alone = {checker: _compiled(funcs, checker) for checker in ("synccheck", "racecheck")}
    assert alone["synccheck"][3] is not None and alone["racecheck"][3] is not None
    assert alone["synccheck"][4] is None and alone["racecheck"][4] is None

    for checker, sibling in (("synccheck", "racecheck"), ("racecheck", "synccheck")):
        paired = _compiled(funcs, checker, sibling)
        assert len(paired) == 6
        manifest, _, host_abi, template, failure, sibling_template = paired
        assert manifest == alone[checker][0]
        assert host_abi == alone[checker][2]
        assert failure is None
        assert template == alone[checker][3]
        assert sibling_template == alone[sibling][3]
    assert alone["synccheck"][3] != alone["racecheck"][3]


def test_forced_splits_reach_the_sibling_rendering(monkeypatch):
    """The forced corpus renders split helpers, so the equality above covers them."""

    _force_splits(monkeypatch)
    funcs = source_kernels(normalize_transpile_source(kernels.mbarrier_phase_reuse))
    template = _compiled(funcs, "synccheck", "racecheck")[5]
    assert "numsim_split_kernel_0" in template
    assert "NumSimModuleFuture" in template or "NumSimFuture_" in template
    assert "RaceCheckWarpEngine" in template and "SyncCheckWarpEngine" not in template


def test_a_sibling_needs_both_analysis_checkers():
    funcs = source_kernels(normalize_transpile_source(kernels.lane_add))
    with pytest.raises(ValueError, match="pairs the two native analysis checkers"):
        compile_native_module(
            funcs, analysis_capable=False, analysis_checker=None, sibling_checker="racecheck"
        )
    with pytest.raises(ValueError, match="pairs the two native analysis checkers"):
        _compiled(funcs, "synccheck", "numsim")
