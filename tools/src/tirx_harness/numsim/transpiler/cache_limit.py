"""An optional limit on what the simulator's caches hold per kernel.

``NUMSIM_CACHE_MAX_BYTES`` bounds the stored compiles and artifacts, which otherwise only grow. It is
for a cache on a small file system, such as a sandbox's. Without it nothing here removes anything.

Before a new entry is written, the least recently used ones go until the rest fits the limit. The
engine snapshots and dependency builds, which every kernel shares, never go, and neither does an
entry that a running check uses. The entry that is about to be written is not counted, so the caches
can exceed the limit by the kernel that is being checked.
"""

from __future__ import annotations

import errno
import fcntl
import os
import shutil
from contextlib import suppress
from pathlib import Path

from .cache import default_build_cache_root, default_cache_root

LIMIT_ENV = "NUMSIM_CACHE_MAX_BYTES"
# tmp/<prefix><key>-<random> is written under locks/<lock><key>.lock; without a prefix it is a compile
# ("") or a build ("artifact-").
_WORK_FOLDERS = {
    "engine-": ("engine-",),
    "dependencies-state-": ("dependencies-",),
    "dependencies-": ("dependencies-",),
    "materialize-": ("",),
    "": ("", "artifact-"),
}
_KEY_CHARS = 64


def cache_limit() -> int | None:
    raw = os.environ.get(LIMIT_ENV)
    if not raw:
        return None
    if not raw.isdecimal():
        raise ValueError(f"{LIMIT_ENV} must be a number of bytes, not {raw!r}")
    return int(raw)


def _use_path(root: Path, key: str) -> Path:
    return root / "locks" / f"{key}.use"


class EntryUse:
    """Keeps the entries of one key in `roots` from being removed until `release`."""

    def __init__(self, key: str, *roots: Path) -> None:
        self._files = []
        if cache_limit() is None:
            return
        for root in dict.fromkeys(roots):
            path = _use_path(root, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            file = path.open("a+")
            self._files.append(file)
            fcntl.flock(file.fileno(), fcntl.LOCK_SH)
            # The time of the last use, by which make_room orders the entries.
            os.utime(path)

    def release(self) -> None:
        while self._files:
            self._files.pop().close()

    def __enter__(self) -> EntryUse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def link_or_copy(source: Path, target: Path) -> None:
    """Store `source` once more at `target`: with a limit as a second name of the same file."""

    if cache_limit() is not None:
        try:
            os.link(source, target)
            return
        except OSError as error:
            if error.errno == errno.ENOSPC:
                raise
    shutil.copy2(source, target)


def _entries(root: Path) -> list[Path]:
    """The folder of every kernel entry below a cache root; its name is its key."""

    found: list[Path] = []
    for folder in (root / "artifacts", root / "entries"):
        with suppress(OSError):
            found.extend(path for path in folder.iterdir() if len(path.name) == _KEY_CHARS)
    return found


def _files(folder: Path) -> list[os.stat_result]:
    found = []
    for directory, _, names in os.walk(folder):
        for name in names:
            with suppress(OSError):
                found.append(os.lstat(os.path.join(directory, name)))
    return found


class _Free:
    """Holds the lock at `path` when nobody else does."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a+")
        try:
            fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.held = True
        except BlockingIOError:
            self.held = False

    def __enter__(self) -> bool:
        return self.held

    def __exit__(self, *_exc: object) -> None:
        self._file.close()


def _remove_abandoned_work(root: Path) -> None:
    """Remove the work folders of builds that were killed: nobody holds the lock they are written under."""

    with suppress(OSError):
        for path in list((root / "tmp").iterdir()):
            prefix = next((p for p in _WORK_FOLDERS if p and path.name.startswith(p)), "")
            key, rest = path.name[len(prefix) :][:_KEY_CHARS], path.name[len(prefix) + _KEY_CHARS :]
            if len(key) != _KEY_CHARS or not rest.startswith("-"):
                continue
            locks = [root / "locks" / f"{lock}{key}.lock" for lock in _WORK_FOLDERS[prefix]]
            with _Free(locks[0]) as first, _Free(locks[-1]) as last:
                if first and (last or len(locks) == 1):
                    shutil.rmtree(path, ignore_errors=True)


def make_room(*roots: Path) -> None:
    """Bring the kernel entries of the default caches and of `roots` under the limit."""

    limit = cache_limit()
    if limit is None:
        return
    default = default_cache_root()
    roots = tuple(dict.fromkeys((default / "compile", default_build_cache_root(), default, *roots)))
    # inode -> its size and how many of the entries name it: the local and the shared artifact share files.
    sizes: dict[tuple[int, int], list[int]] = {}
    entries = []
    for root in roots:
        _remove_abandoned_work(root)
        for path in _entries(root):
            files = _files(path)
            for file in files:
                sizes.setdefault((file.st_dev, file.st_ino), [file.st_blocks * 512, 0])[1] += 1
            used = 0.0
            for stamp in (_use_path(root, path.name), path):  # an entry that was built again is new, too
                with suppress(OSError):
                    used = max(used, stamp.stat().st_mtime)
            entries.append((used, str(path), path, root, files))
    total = sum(size for size, _ in sizes.values())
    for _, _, path, root, files in sorted(entries, key=lambda entry: entry[:2]):
        if total <= limit:
            return
        with _Free(_use_path(root, path.name)) as free:
            if not free:
                continue
            shutil.rmtree(path, ignore_errors=True)
        for file in files:
            names = sizes[file.st_dev, file.st_ino]
            names[1] -= 1
            if not names[1]:
                total -= names[0]
