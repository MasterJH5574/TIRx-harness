"""Native split defaults with per-process overrides used by emission and caches."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .native_frontend import default_split_thresholds

_DEFAULTS = default_split_thresholds()
SPLIT_THRESHOLD_NAMES = tuple(sorted(_DEFAULTS))
globals().update(_DEFAULTS)
_LANE_GROUPS: ContextVar[bool] = ContextVar("numsim_lane_groups", default=False)


@contextmanager
def lane_groups() -> Iterator[None]:
    """Build kernels so that the two sides of a branch that can wait run in turns."""

    token = _LANE_GROUPS.set(True)
    try:
        yield
    finally:
        _LANE_GROUPS.reset(token)


def thresholds() -> dict[str, int]:
    values = {name: globals()[name] for name in SPLIT_THRESHOLD_NAMES}
    if _LANE_GROUPS.get():
        values["_SPLIT_LANE_GROUPS"] = 1
    return values
