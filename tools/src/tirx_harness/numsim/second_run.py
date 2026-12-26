"""How long the second run after a deadlock may take, and what a report says of it."""

from __future__ import annotations

import os
import time

from .apart import ApartError

# The second run runs the part of the kernel after the deadlock too, so it takes many
# times the first. Its limit is processor time, which other programs on the machine
# change little. Measured 2026-12-26 on a kernel of 2,176 warps that stops after 4,128
# of 19,600 polls, with 3 and 8 CPUs, on a free and on a busy node: synccheck took
# 6 to 14 seconds of it before and 100 to 119 in the second run, racecheck 11 to 18 and
# 399 to 468. That is up to 40 times, or a third of the least limit.
_TIMES_FIRST_RUN = 100
_LEAST_CPU_SECONDS = 1200.0

# "<limit> <end>" in seconds, the end as time.time(): what the programs that call the
# checkers with a time limit tell them, the last for a `timeout` in the command itself.
_CALLER_LIMITS = ("TIRX_GATE_LIMIT", "TIRX_COMMAND_LIMIT", "TIRX_TIMEOUT_LIMIT")
_SECONDS_KEPT = 60.0
_SECONDS_WITHOUT_LIMIT = 1800.0


def limits(first_cpu_seconds: float) -> dict[str, float]:
    """The limits for ``run_apart`` after a first run that took this processor time."""

    return {
        "cpu_seconds": max(_LEAST_CPU_SECONDS, _TIMES_FIRST_RUN * first_cpu_seconds),
        "seconds": _seconds_left(),
    }


def _seconds_left() -> float:
    """The time the second run may take so that its caller still gets a result.

    At most half of what the caller has left: the check that follows needs time too.
    """

    left = []
    for name in _CALLER_LIMITS:
        try:
            _, end = map(float, os.environ.get(name, "").split())
        except ValueError:
            continue
        left.append(end - time.time())
    if not left:
        return _SECONDS_WITHOUT_LIMIT
    return min(min(left) / 2, min(left) - _SECONDS_KEPT)


def text(outcome: str) -> str:
    """The sentence of a report about a second run that did not settle the deadlock."""

    return f"The simulator ran the kernel again, with the lanes of a warp in turns; {outcome}."


def without_result(error: ApartError) -> str:
    """The same for a second run that gave no result, or that never started."""

    if error.started:
        return text(f"that run has no result: {error.reason}")
    return (
        "The simulator did not run the kernel again with the lanes of a warp in turns: "
        f"{error.reason}."
    )
