"""What a running check is doing, kept in a file for a caller that may stop it.

A check that is killed cannot say where it was. A caller that wants to know sets
``NUMSIM_POSITION_FILE`` to the path of an open file and writes its own part, the path
of the kernel's source. NumSim keeps the other two parts up to date:

========  =======================================================================
offset    content
========  =======================================================================
0         One line of JSON: ``{"building":true}`` while a simulation is generated and
          compiled; while it runs, the last operation or loop iteration that each worker
          began (``engine-rs/src/position.rs``); ``{"ended":true}`` after it.
8192      The caller's line of JSON: ``{"source": "/path/of/kernel.py"}``.
16384     For each operation id, from 0, two unsigned 32-bit numbers: the line of its
          statement in ``source`` and, for a statement in a function that ``source``
          calls, the line of the outermost call; 0 for none. Before them, their count.
========  =======================================================================

Nothing here changes a check, and a file that cannot be written changes nothing.
"""

from __future__ import annotations

import json
import os
from array import array
from typing import TYPE_CHECKING, Any

from .transpiler.source_map import flatten_source_span

if TYPE_CHECKING:
    from .transpiler.frontend import ModuleSpec

FILE_ENV = "NUMSIM_POSITION_FILE"
CALLER_OFFSET = 8192
LINES_OFFSET = 16384
_MOST_OPERATIONS = 1 << 20


def building() -> None:
    """A simulation is being generated and compiled from here on."""
    _write(lambda _source: (0, b'{"building":true}\n'))


def ended() -> None:
    """No simulation runs any more, also where its process could not say so."""
    _write(lambda _source: (0, b'{"ended":true}\n'))


def describe(spec: ModuleSpec | None) -> None:
    """Write the source lines of the operations of the module that runs next."""
    _write(lambda source: (LINES_OFFSET, _lines(spec, source)))


def _write(part: Any) -> None:
    name = os.environ.get(FILE_ENV)
    if not name:
        return
    try:
        with open(name, "r+b", buffering=0) as file:
            source = json.loads(os.pread(file.fileno(), 8192, CALLER_OFFSET).partition(b"\n")[0])
            offset, data = part(source["source"])
            os.pwrite(file.fileno(), data, offset)
    except (OSError, ValueError, KeyError, TypeError):
        pass


def _lines(spec: ModuleSpec | None, source: str) -> bytes:
    # Operation ids count from 0 in every kernel, and the engine does not say which runs.
    kernels = () if spec is None else spec.kernels
    entries = kernels[0].source_map[:_MOST_OPERATIONS] if len(kernels) == 1 else ()
    own: dict[str, bool] = {}
    table = array("I", [len(entries)]) + array("I", bytes(8 * len(entries)))
    for entry in entries:
        lines = []
        for span in flatten_source_span(entry.span):
            name = span.source_name
            if name not in own:
                own[name] = os.path.realpath(name) == source
            if own[name]:
                lines.append(span.line)
        if lines and entry.op_id < len(entries):
            table[1 + 2 * entry.op_id] = lines[-1]
            table[2 + 2 * entry.op_id] = lines[0] if len(lines) > 1 else 0
    return table.tobytes()


__all__ = ["CALLER_OFFSET", "FILE_ENV", "LINES_OFFSET", "building", "describe", "ended"]
