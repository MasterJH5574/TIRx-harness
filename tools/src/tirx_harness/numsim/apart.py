"""Run one function in a process of its own.

For work whose failure must not reach the caller: a crash, a full memory or an
endless run ends that process only.
"""

from __future__ import annotations

import ctypes
import importlib
import pickle
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import position

_REQUEST, _RESULT, _LOG = "request", "result", "log"


class ApartError(Exception):
    """The process ended without a result; the text says how."""


def run_apart(function: str, *arguments: Any, seconds: float) -> Any:
    """Return ``function(*arguments)`` of a new process, or raise :class:`ApartError`.

    ``function`` is ``"module:name"``. Arguments and result are pickled.
    """

    try:
        request = pickle.dumps((function, arguments))
    except Exception as error:
        raise ApartError(f"the arguments cannot be sent: {_text(error)}") from error
    try:
        with tempfile.TemporaryDirectory(
            prefix="numsim-apart-", ignore_cleanup_errors=True
        ) as name:
            done, value = _run_in(Path(name), request, seconds)
    except OSError as error:
        # No temporary folder, a full disk, or no new process.
        raise ApartError(f"it did not start: {_text(error)}") from error
    finally:
        position.ended()  # also when the process was stopped in a simulation
    if not done:
        raise ApartError(value)
    return value


def _run_in(folder: Path, request: bytes, seconds: float) -> tuple[bool, Any]:
    (folder / _REQUEST).write_bytes(request)
    start = (
        f"import sys; sys.path[:] = {sys.path!r}; "
        f"from {__name__} import _main; _main({str(folder)!r})"
    )
    with (folder / _LOG).open("wb") as log:
        try:
            code = subprocess.run(
                [sys.executable, "-c", start],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=seconds,
            ).returncode
        except subprocess.TimeoutExpired:
            raise ApartError(f"it took longer than {seconds:g} seconds") from None
    if code < 0:
        raise ApartError(f"it was ended by {_signal_name(-code)}")
    try:
        return pickle.loads((folder / _RESULT).read_bytes())
    except Exception as error:
        raise ApartError(f"it ended with code {code} and no result") from error


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _main(name: str) -> None:
    folder = Path(name)
    _end_with_the_caller()
    try:
        function, arguments = pickle.loads((folder / _REQUEST).read_bytes())
        module, _, attribute = function.partition(":")
        result = (True, getattr(importlib.import_module(module), attribute)(*arguments))
        data = pickle.dumps(result)
    except Exception as error:
        data = pickle.dumps((False, _text(error)))
    (folder / _RESULT).write_bytes(data)


def _end_with_the_caller() -> None:
    """On Linux: end when the caller does, and be the first to go when memory runs out."""

    if not sys.platform.startswith("linux"):
        return
    set_parent_death_signal = 1
    ctypes.CDLL(None).prctl(set_parent_death_signal, signal.SIGKILL)
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
