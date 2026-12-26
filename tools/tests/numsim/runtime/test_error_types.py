"""An engine error about an address or a lifetime says which rule it breaks by its type.

`EngineError::out_of_bounds` and `EngineError::refused` take an `ErrorType`, so the
compiler asks for it. An `EngineError::message` has none, and its reader must take it
for "not proven": this test finds the messages that need a type or an entry here.
"""

from __future__ import annotations

import re
from pathlib import Path

import tirx_harness.numsim as numsim

ENGINE = Path(numsim.__file__).parent / "engine-rs" / "src"
FRONTEND = Path(__file__).parents[3] / "frontend-rs" / "src"
ABOUT_AN_ADDRESS = re.compile(
    r"\balign|\bmisalign|outside|out of (bounds|range)|exceed|past the end|already released"
)
# Deliberately without a type: they prove nothing about an address of the kernel.
DELIBERATE = re.compile(
    "|".join(
        (
            # The engine's own integers, ids and capacities.
            r"exceeds? (its |the )?(i64|int64|i128|u32|u64|uint32|usize|token capacity|scheduler namespace)",
            r"exceeds 32 bits|outside uint32",
            r"exceeds? the (32-bit PTX operand|modeled cluster address fields|expected arrival count)",
            r"exceeds? (warp size|its element domain|its K extent|topology default)",
            r"outside (the |a |every |its )?(launch|warp|issuing lane|issuing cluster|topology|\{WARP_SIZE)",
            r"outside (parent mask|operand|its matrix|its datapath layout|\[0, |\[\{|0\.\.)",
            r"outside its issuing lane|outside warp size|topology with",
            # A value of an instruction or of a TensorMap, not an address.
            r"outside (the defined|16 bits|1\.\.|descriptor ranges)|exceeds total size",
            r"^TensorMap row uses|^align(8|16) (packed|padded) FP4|^absolute LDO requires",
            # What the engine cannot copy in one run.
            r"not transfer-unit aligned|not a whole aligned element|must name one aligned warp",
            r"alignment validation requires|does not match this warp's|before full completion",
        )
    )
)


def untyped_messages():
    for path in sorted(ENGINE.rglob("*.rs")):
        text = path.read_text().split("\n#[cfg(test)]\nmod ")[0]
        for call in re.finditer(r"EngineError::message\(", text):
            depth, end = 1, call.end()
            while depth:
                depth += {"(": 1, ")": -1}.get(text[end], 0)
                end += 1
            parts = re.findall(r'"((?:[^"\\]|\\.)*)"', text[call.end() : end], re.S)
            line = text.count("\n", 0, call.start()) + 1
            yield f"{path.relative_to(ENGINE)}:{line}", re.sub(r"\\\s+", "", "".join(parts))
    # The messages in the code that the frontend writes.
    for path in sorted(FRONTEND.rglob("*.rs")):
        for call in re.finditer(r'EngineError::message\((?:format!\()?\\"(.*?)\\"', path.read_text()):
            yield path.name, call[1]


def test_every_error_about_an_address_has_a_type():
    found = list(untyped_messages())
    assert len(found) > 500, "the engine's messages were not found"
    missing = [
        f"{where}: {message}"
        for where, message in found
        if ABOUT_AN_ADDRESS.search(message) and not DELIBERATE.search(message)
    ]
    assert not missing, "\n".join(missing)
