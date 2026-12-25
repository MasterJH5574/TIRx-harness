"""The optional limit on what the simulator's caches hold per kernel (cache_limit)."""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys

import pytest

from tirx_harness.numsim.transpiler import cache_limit

_SIZE = 1 << 20


@pytest.fixture
def caches(monkeypatch, tmp_path):
    monkeypatch.setenv("NUMSIM_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("NUMSIM_BUILD_CACHE_DIR", str(tmp_path / "build"))
    monkeypatch.setenv(cache_limit.LIMIT_ENV, str(3 * _SIZE + _SIZE // 2))
    return tmp_path


def _entry(folder, digit, used, size=_SIZE):
    path = folder / (digit * 64)
    path.mkdir(parents=True)
    (path / "module.so").write_bytes(os.urandom(size))
    os.utime(path, (used, used))
    return path


def test_the_least_recently_used_entries_go_and_shared_parts_stay(caches):
    old = _entry(caches / "build" / "artifacts", "a", 1)
    compiled = _entry(caches / "compile" / "entries", "b", 2)
    recent = [_entry(caches / "build" / "artifacts", d, 3 + i) for i, d in enumerate("cde")]
    shared = [
        _entry(caches / "build" / part, "f", 0, 4 * _SIZE)
        for part in ("engines", "dependencies", "cargo-target")
    ]
    cache_limit.make_room()
    assert not old.exists() and not compiled.exists()
    assert all(path.exists() for path in recent + shared)


def test_a_use_makes_an_old_entry_recent(caches):
    folder = caches / "build" / "artifacts"
    entries = {d: _entry(folder, d, 1 + i) for i, d in enumerate("abcd")}
    with cache_limit.EntryUse("a" * 64, caches / "build"):
        pass
    cache_limit.make_room()
    assert [d for d, path in entries.items() if path.exists()] == ["a", "c", "d"]


def test_an_entry_that_was_built_again_is_recent(caches):
    folder = caches / "build" / "artifacts"
    with cache_limit.EntryUse("a" * 64, caches / "build"):
        pass
    os.utime(cache_limit._use_path(caches / "build", "a" * 64), (1, 1))  # used long ago and removed since
    entries = {d: _entry(folder, d, used) for d, used in zip("abcd", (9, 2, 3, 4))}
    cache_limit.make_room()
    assert [d for d, path in entries.items() if path.exists()] == ["a", "c", "d"]


@pytest.mark.parametrize("killed", [False, True])
def test_an_entry_in_use_by_another_process_stays_until_that_process_ends(caches, killed):
    folder = caches / "build" / "artifacts"
    entries = {d: _entry(folder, d, 1 + i) for i, d in enumerate("abcd")}
    code = (
        "import sys, pathlib; from tirx_harness.numsim.transpiler.cache_limit import EntryUse\n"
        "use = EntryUse('a' * 64, pathlib.Path(sys.argv[1])); print('held', flush=True); sys.stdin.read()"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(caches / "build")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline() == "held\n"
        os.utime(caches / "build" / "locks" / f"{'a' * 64}.use", (1, 1))
        cache_limit.make_room()
        assert [d for d, path in entries.items() if path.exists()] == ["a", "c", "d"]
    finally:
        if killed:
            child.kill()
        child.communicate("")
    # The killed check's file is still there; its lock is not.
    assert (caches / "build" / "locks" / f"{'a' * 64}.use").exists()
    _entry(folder, "e", 9)
    os.utime(caches / "build" / "locks" / f"{'a' * 64}.use", (1, 1))
    cache_limit.make_room()
    assert not entries["a"].exists()


def test_an_entry_larger_than_the_limit_stays_while_it_is_used(caches):
    entry = _entry(caches / "build" / "artifacts", "a", 1, 9 * _SIZE)
    with cache_limit.EntryUse("a" * 64, caches / "build"):
        cache_limit.make_room()
        assert (entry / "module.so").stat().st_size == 9 * _SIZE
    cache_limit.make_room()
    assert not entry.exists()


def test_files_that_two_entries_share_count_once(caches):
    first = _entry(caches / "build" / "artifacts", "a", 1, 3 * _SIZE)
    second = caches / "artifacts" / ("a" * 64)
    second.mkdir(parents=True)
    cache_limit.link_or_copy(first / "module.so", second / "module.so")
    cache_limit.make_room()
    assert first.exists() and second.exists()


@pytest.mark.parametrize(
    ("root", "name", "lock"),
    [
        ("build", "{key}-x1", "artifact-{key}"),
        ("build", "dependencies-{key}-x1", "dependencies-{key}"),
        ("build", "dependencies-state-{key}-x1", "dependencies-{key}"),
        ("build", "engine-{key}-x1", "engine-{key}"),
        (".", "materialize-{key}-x1", "{key}"),
        ("compile", "{key}-x1", "{key}"),
    ],
)
def test_only_an_abandoned_work_folder_goes(caches, root, name, lock):
    key = "a" * 64
    work = caches / root / "tmp" / name.format(key=key)
    work.mkdir(parents=True)
    other = work.parent / "somebody's"
    other.mkdir()
    lock_path = caches / root / "locks" / f"{lock.format(key=key)}.lock"
    lock_path.parent.mkdir(parents=True)
    with lock_path.open("a+") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX)
        cache_limit.make_room()
        assert work.exists()
    cache_limit.make_room()
    assert not work.exists() and other.exists()


def test_without_a_limit_nothing_changes(caches, monkeypatch):
    monkeypatch.delenv(cache_limit.LIMIT_ENV)
    entries = [_entry(caches / "build" / "artifacts", d, 1) for d in "abcdef"]
    work = caches / "build" / "tmp" / f"{'a' * 64}-x1"
    work.mkdir(parents=True)
    with cache_limit.EntryUse("a" * 64, caches / "build"):
        cache_limit.make_room()
    cache_limit.link_or_copy(entries[0] / "module.so", caches / "copy")
    assert all(path.exists() for path in [*entries, work])
    assert (caches / "copy").stat().st_nlink == 1 and not (caches / "build" / "locks").exists()


def test_a_limit_that_is_no_number_is_refused(monkeypatch):
    monkeypatch.setenv(cache_limit.LIMIT_ENV, "2g")
    with pytest.raises(ValueError, match="number of bytes"):
        cache_limit.cache_limit()
