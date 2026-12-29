"""One address, however a kernel spells its pointer.

TIRx prints a tensor and ``tensor.data`` as the same C variable, so
``ptr_byte_offset(tensor, n)`` is the address ``ptr_byte_offset(tensor.data, n)``
is. Each spelling must read and write the same bytes and get the same findings.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tirx_harness.numsim import Engine, transpile
from tvm_tirx.script import tirx as T

F32 = 'ty=T.Ptr("float32", "{scope}")'
PLAIN = "T.ptr_byte_offset({tile}.data, {at}, " + F32 + ")"
SPELLINGS = {
    "tensor": "T.ptr_byte_offset({tile}, {at}, " + F32 + ")",
    "nested": f"T.ptr_byte_offset(T.ptr_byte_offset({{tile}}, 64, {F32}), ({{at}}) - 64, {F32})",
    "cast": f"T.ptr_byte_offset(T.reinterpret({{tile}}.data, ty=T.Ptr('uint8')), {{at}}, {F32})",
    "handle": "T.handle_add_byte_offset({tile}.data, {at})",
    "int64": "T.ptr_byte_offset({tile}, T.int64({at}), " + F32 + ")",
}
EACH = pytest.mark.parametrize("spelling", SPELLINGS.values(), ids=SPELLINGS)
CHECKERS = pytest.mark.parametrize("checker", [racecheck, synccheck])

# `b` is the second half of a 256-byte shared window.
KERNEL = """@T.function
def kernel(n: T.int32, source: T.Tensor((32,), "float32"), output: T.Tensor((32,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=256))
    lane = T.cuda.lane_id()
    value = T.alloc_local((1,), "float32")
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    b = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 128, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
    )
    T.ptx.st.shared.f32({store}, source[lane])
    T.cuda.cta_sync()
    T.ptx.ld.shared.f32(value[0], {load})
    T.ptx.st.global_.f32({out}, value[0])
"""


def _kernel(spelling: str, at: str = "lane * 4"):
    text = KERNEL.format(
        store=spelling.format(tile="b", at=at, scope="shared.dyn"),
        load=spelling.format(tile="b", at="n * 31 - lane * 4", scope="shared.dyn"),
        # TIRx compiles a bare kernel argument on the host only.
        out=spelling.replace("{tile},", "{tile}.data,").format(
            tile="output", at="lane * 4", scope="global"
        ),
    )
    return tvm_tirx.script.from_source(text, {"T": T})


def _inputs():
    return {
        "n": 4,
        "source": np.arange(1, 33, dtype=np.float32),
        "output": np.zeros(32, dtype=np.float32),
    }


@EACH
def test_every_spelling_reaches_the_same_bytes(spelling, tmp_path) -> None:
    function = _kernel(spelling)
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"][::-1])
    assert racecheck(function, _inputs()).verdict == "clean"


def _findings(checker, spelling, at):
    report = checker(_kernel(spelling, at), _inputs())
    found = []
    for finding in report.findings:
        overlap = finding.details.get("overlap") or {}
        found.append((finding.kind, overlap.get("byte_offset"), overlap.get("byte_len")))
    return report.verdict, sorted(found, key=str)


@EACH
@CHECKERS
@pytest.mark.parametrize(
    "at",
    [
        pytest.param("lane * 4 + 4", id="past the window"),
        pytest.param("lane * 4 - 132", id="before the window"),
        pytest.param("lane * 4 + 2 - (lane // 31) * 4", id="misaligned"),
        pytest.param("lane // 2 * 4", id="race"),
    ],
)
def test_a_wrong_address_is_found_in_every_spelling(checker, spelling, at) -> None:
    verdict, found = _findings(checker, PLAIN, at)
    assert (verdict, found) == _findings(checker, spelling, at)
    if checker is racecheck or "// 2" not in at:
        assert verdict == "error" and found
