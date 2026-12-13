"""The default Synccheck event caps admit a launch of a few million effects.

Synccheck charges the effects of its one concrete execution to
``max_events_per_run`` and ``max_total_events`` only after that execution has
completed. A kernel past the old one-million cap was fully executed and then
reported incomplete; under the defaults it now gets the verdict its execution
supports: clean when correct, and still an error when a barrier diverges.
"""

from __future__ import annotations

import numpy as np

from tirx_harness import numsim, synccheck
from tirx_harness.numsim.checkers import _run_synccheck
from tvm_tirx.script import tirx as T

# 32 warps x 40,000 CTA barriers: over a million synchronization effects.
_ROUNDS = 40_000


@T.function
def native_many_cta_barriers(rounds: T.int32, seed: T.int32, output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=1024))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    for step in T.serial(rounds):
        # The seeded defect: lane 0 of warp 0 skips the last barrier, so the
        # warp reaches a warp-collective bar.sync with 31 lanes.
        if (seed == 0) or (warp != 0) or (lane != 0) or (step != rounds - 1):
            T.ptx.bar.sync(T.uint32(1), T.uint32(1024))
    if lane == 0:
        output[warp] = warp


def _inputs(seed: int) -> dict:
    return {
        "rounds": np.int32(_ROUNDS),
        "seed": np.int32(seed),
        "output": np.zeros(32, dtype=np.int32),
    }


def test_default_caps_check_a_correct_launch_past_one_million_effects() -> None:
    old_limits = numsim.ResourceLimits(
        max_schedules=10_000,
        max_backtrack_nodes=100_000,
        max_events_per_run=1_000_000,
        max_total_events=10_000_000,
        max_loop_steps=10_000_000,
        max_wall_time_ms=30_000,
        max_diagnostic_bytes=16 * 1024 * 1024,
    )
    capped = _run_synccheck(native_many_cta_barriers, _inputs(0), resource_limits=old_limits)
    assert capped.verdict == "incomplete", capped.format()
    (incomplete,) = capped.to_dict()["native"]["incomplete"]
    assert incomplete["reason"] == "resource_limit"
    assert incomplete["resource"] == "events_per_run"
    assert incomplete["usage"]["value"] > 1_000_000

    report = synccheck(native_many_cta_barriers, _inputs(0))
    report.require_clean()
    assert report.to_dict()["native"]["incomplete"] == []


def test_default_caps_still_report_a_seeded_barrier_divergence() -> None:
    report = synccheck(native_many_cta_barriers, _inputs(1))
    assert report.verdict == "error", report.format()
    assert [(finding.status, finding.kind) for finding in report.findings] == [
        ("error", "warp_collective_divergence")
    ]
