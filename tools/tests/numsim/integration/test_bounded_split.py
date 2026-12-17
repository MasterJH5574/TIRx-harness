"""Split helpers bound generated function size and never change what a kernel computes or checks.

A kernel unrolled at trace time (one long varying branch, a long uniform
branch, scalar bindings between statements, a barrier with shared state
crossing it, and a loop with ``continue``/``break``) is emitted twice: with
the default split thresholds, where every generated function stays bounded,
and with every split disabled, where the same statements form one huge
function. Outputs, Synccheck reports and Racecheck reports (of a clean and of
a racy variant) must be identical, and the outputs must match NumPy.
"""

from __future__ import annotations

import importlib.util
import re
import sys

import numpy as np
import pytest

from tirx_harness import numsim, racecheck, synccheck
from tirx_harness.numsim.checker_runner import transpile_native_checker_artifact
from tirx_harness.numsim.transpiler import suspend_scaffold

_STEPS = 160
# The largest generated function the default thresholds may produce for this kernel. The root
# budget is 1,024 lines; one statement group or helper prologue can overshoot it modestly.
_BOUNDED_FUNCTION_LINES = 2048


def _kernel_source(racy: bool) -> str:
    """A kernel whose Python-level loops unroll at trace time, as the slow gate kernels do."""

    varying = "\n".join(
        f"        acc[0] = (acc[0] * 3 + {step}) % 1009\n"
        f"        trace[{step % 8}, tid] = acc[0]"
        for step in range(_STEPS)
    )
    uniform = "\n".join(
        f"        step_{step}: T.let = (acc[0] + {step}) % 997\n"
        f"        acc[0] = step_{step} * 2 % 991"
        for step in range(_STEPS // 2)
    )
    after_barrier = "\n".join(
        f"    acc[0] = (acc[0] + shared[(tid + {step + 1}) % 64]) % 1013" for step in range(_STEPS // 2)
    )
    barrier = "" if racy else "    T.cuda.cta_sync()\n"
    return f'''
from tvm_tirx.script import tirx as T


@T.function
def long_kernel(
    source: T.Tensor((64,), "int32"),
    output: T.Tensor((64,), "int32"),
    trace: T.Tensor((8, 64), "int32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    tid = T.meta_var(warp * 32 + lane)
    shared = T.alloc_shared((64,), "int32")
    acc = T.alloc_local((1,), "int32")
    acc[0] = source[tid]
    if lane < 20:
{varying}
    else:
        acc[0] = acc[0] + 7
    if warp == 1:
{uniform}
    shared[tid] = acc[0]
{barrier}{after_barrier}
    for step in T.serial(6):
        if lane == step:
            continue
        if lane > 28:
            break
        acc[0] = (acc[0] + step * 5) % 1019
    output[tid] = acc[0]
'''


def _reference(source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros(64, dtype=np.int64)
    trace = np.zeros((8, 64), dtype=np.int64)
    after_first: list[int] = []
    for tid in range(64):
        warp, lane = divmod(tid, 32)
        acc = int(source[tid])
        if lane < 20:
            for step in range(_STEPS):
                acc = (acc * 3 + step) % 1009
                trace[step % 8, tid] = acc
        else:
            acc += 7
        if warp == 1:
            for step in range(_STEPS // 2):
                acc = ((acc + step) % 997) * 2 % 991
        after_first.append(acc)
    shared = list(after_first)
    for tid in range(64):
        warp, lane = divmod(tid, 32)
        acc = after_first[tid]
        for step in range(_STEPS // 2):
            acc = (acc + shared[(tid + step + 1) % 64]) % 1013
        for step in range(6):
            if lane == step:
                continue
            if lane > 28:
                break
            acc = (acc + step * 5) % 1019
        output[tid] = acc
    return output.astype(np.int32), trace.astype(np.int32)


def _load(tmp_path, racy: bool):
    path = tmp_path / f"long_kernel_{'racy' if racy else 'clean'}.py"
    path.write_text(_kernel_source(racy))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(path.stem, None)
    return module.long_kernel


def _unsplit(monkeypatch) -> None:
    for name in suspend_scaffold.SPLIT_THRESHOLD_NAMES:
        monkeypatch.setattr(suspend_scaffold, name, 0 if name.endswith("_EXTENT") else 2**62)


def _function_lines(source: str) -> list[int]:
    sizes, start = [], None
    for index, line in enumerate(source.split("\n")):
        if start is None:
            match = re.match(r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+\w+", line)
            if match:
                start = (index, len(match.group(1)))
        elif line.rstrip() == " " * start[1] + "}":
            sizes.append(index - start[0])
            start = None
    return sizes


def _inputs():
    source = (np.arange(64, dtype=np.int32) * 37 + 11) % 1009
    return {
        "source": source.astype(np.int32),
        "output": np.zeros(64, dtype=np.int32),
        "trace": np.zeros((8, 64), dtype=np.int32),
    }


def _findings(report) -> list:
    payload = report.to_dict()
    return [
        {key: finding.get(key) for key in ("status", "kind", "message", "id")}
        for finding in payload["findings"]
    ]


def _run(tmp_path, kernel, cache):
    inputs = _inputs()
    module = numsim.transpile(kernel, cache_dir=tmp_path / cache)
    result = numsim.Engine().run(module, inputs, outputs=["output", "trace"])
    sizes = {
        "numsim": _function_lines(module.rust_source),
        "racecheck": _function_lines(
            transpile_native_checker_artifact(
                "racecheck", kernel, cache_dir=tmp_path / cache
            ).rust_source
        ),
    }
    return result, sizes


def test_long_kernel_outputs_match_numpy_split_or_not(tmp_path, monkeypatch):
    kernel = _load(tmp_path, racy=False)
    expected_output, expected_trace = _reference(_inputs()["source"])
    sizes = {}
    for split in ("default", "unsplit"):
        with monkeypatch.context() as patch:
            if split == "unsplit":
                _unsplit(patch)
            result, sizes[split] = _run(tmp_path, kernel, split)
        np.testing.assert_array_equal(result.outputs["output"], expected_output, err_msg=split)
        np.testing.assert_array_equal(result.outputs["trace"], expected_trace, err_msg=split)
    for artifact in ("numsim", "racecheck"):
        default, unsplit = sizes["default"][artifact], sizes["unsplit"][artifact]
        assert max(default) <= _BOUNDED_FUNCTION_LINES, (artifact, max(default))
        assert len(default) > 20, (artifact, len(default))
        # Without splits the same statements form one far larger function, so the bound above
        # is the splitting's doing.
        assert max(unsplit) > 2 * max(default), (artifact, max(unsplit), max(default))


@pytest.mark.parametrize("racy", [False, True], ids=["clean", "racy"])
def test_split_and_unsplit_checker_reports_are_identical(tmp_path, monkeypatch, racy):
    kernel = _load(tmp_path, racy=racy)
    reports = {}
    for split in ("default", "unsplit"):
        with monkeypatch.context() as patch:
            if split == "unsplit":
                _unsplit(patch)
            inputs = _inputs()
            reports[split] = {
                "synccheck": synccheck(kernel, inputs),
                "racecheck": racecheck(kernel, inputs),
            }
    for tool in ("synccheck", "racecheck"):
        default, unsplit = reports["default"][tool], reports["unsplit"][tool]
        assert default.verdict == unsplit.verdict, (tool, default.format(), unsplit.format())
        assert _findings(default) == _findings(unsplit), tool
    if racy:
        assert reports["default"]["racecheck"].verdict == "error"
        assert any(f["kind"] == "data_race" for f in _findings(reports["default"]["racecheck"]))
    else:
        for tool in ("synccheck", "racecheck"):
            reports["default"][tool].require_clean()
