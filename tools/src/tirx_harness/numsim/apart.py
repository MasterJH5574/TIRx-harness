"""Run one function in a process of its own.

For work whose failure must not reach the caller: a crash, a full memory or an
endless run ends that process only.
"""

from __future__ import annotations

import ctypes
import importlib
import math
import pickle
import resource
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import position

_REQUEST, _RESULT, _LOG = "request", "result", "log"
_cpu_seconds: float | None = None  # of run_apart, in the process it started


class ApartError(Exception):
    """The process ended without a result; the text says how.

    ``reason`` is for a report: it has no limits and no text of an exception, which can
    name files. ``started`` is false when ``function`` never ran.
    """

    def __init__(self, text: str, reason: str, *, started: bool = True) -> None:
        super().__init__(text)
        self.reason = reason
        self.started = started


def run_apart(
    function: str, *arguments: Any, seconds: float, cpu_seconds: float | None = None
) -> Any:
    """Return ``function(*arguments)`` of a new process, or raise :class:`ApartError`.

    ``function`` is ``"module:name"``. Arguments and result are pickled. The process
    ends after ``seconds``, and when it has used ``cpu_seconds`` of processor time
    since ``function`` called :func:`start_cpu_limit`.
    """

    if seconds <= 0:
        raise ApartError(
            "there was no time left for it", "there was no time left for it", started=False
        )
    try:
        request = pickle.dumps((function, arguments, cpu_seconds))
    except Exception as error:
        raise ApartError(
            f"the arguments cannot be sent: {_text(error)}", "it could not start", started=False
        ) from error
    try:
        with tempfile.TemporaryDirectory(
            prefix="numsim-apart-", ignore_cleanup_errors=True
        ) as name:
            done, value = _run_in(Path(name), request, seconds, cpu_seconds)
    except OSError as error:
        # No temporary folder, a full disk, or no new process.
        raise ApartError(
            f"it did not start: {_text(error)}", "it could not start", started=False
        ) from error
    finally:
        position.ended()  # also when the process was stopped in a simulation
    if not done:
        raise ApartError(value, "it ended with an error of the simulator")
    return value


def _run_in(
    folder: Path, request: bytes, seconds: float, cpu_seconds: float | None
) -> tuple[bool, Any]:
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
            raise ApartError(
                f"it took longer than {round(seconds, 1):g} seconds", "it reached its time limit"
            ) from None
    if code == -signal.SIGXCPU and cpu_seconds is not None:
        raise ApartError(
            f"it used more than {cpu_seconds:.0f} seconds of processor time",
            "it reached its limit of processor time",
        )
    if code < 0:
        reason = f"it was ended by {_signal_name(-code)}"
        raise ApartError(reason, reason)
    try:
        return pickle.loads((folder / _RESULT).read_bytes())
    except Exception as error:
        raise ApartError(
            f"it ended with code {code} and no result", "it ended without a result"
        ) from error


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def start_cpu_limit() -> None:
    """Count the processor time of this process against ``cpu_seconds`` from here on."""

    if _cpu_seconds is None:
        return
    end = math.ceil(time.process_time() + _cpu_seconds)
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    if hard != resource.RLIM_INFINITY:
        end = min(end, hard)
    signal.signal(signal.SIGXCPU, signal.SIG_DFL)
    # The signal would also write the memory of the process to a file.
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    resource.setrlimit(resource.RLIMIT_CPU, (end, hard))


def _main(name: str) -> None:
    global _cpu_seconds
    folder = Path(name)
    _end_with_the_caller()
    try:
        function, arguments, _cpu_seconds = pickle.loads((folder / _REQUEST).read_bytes())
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
