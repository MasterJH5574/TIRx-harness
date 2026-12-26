"""A failure of a process of its own never reaches the caller."""

from __future__ import annotations

import errno

import pytest

from tirx_harness.numsim.apart import ApartError, run_apart


def test_the_result_comes_back() -> None:
    assert run_apart("operator:add", [1], [2], seconds=60) == [1, 2]


@pytest.mark.parametrize(
    "function, arguments, expected",
    [
        ("os:abort", (), "SIGABRT"),
        ("ctypes:string_at", (0,), "SIGSEGV"),
        ("os:_exit", (3,), "code 3"),
        ("operator:truediv", (1, 0), "ZeroDivisionError"),
        ("no_such_module:f", (), "ModuleNotFoundError"),
        ("operator:add", (lambda: 0, 1), "cannot be sent"),
    ],
)
def test_every_failure_is_one_error_that_says_how(function, arguments, expected) -> None:
    with pytest.raises(ApartError, match=expected):
        run_apart(function, *arguments, seconds=60)


def test_a_missing_temporary_folder_or_a_full_disk_is_the_same_error(monkeypatch) -> None:
    from tirx_harness.numsim import apart

    with monkeypatch.context() as patch:
        patch.setattr(apart.tempfile, "tempdir", "/nowhere")
        with pytest.raises(ApartError, match="it did not start: FileNotFoundError"):
            run_apart("operator:add", 1, 2, seconds=60)

    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(apart.Path, "write_bytes", full)
    with pytest.raises(ApartError, match="No space left on device"):
        run_apart("operator:add", 1, 2, seconds=60)


def test_an_endless_run_is_ended() -> None:
    with pytest.raises(ApartError, match="longer than 0.5 seconds"):
        run_apart("time:sleep", 60, seconds=0.5)


BURN = "end = time.process_time() + 2\nwhile time.process_time() < end: pass\n"
LIMIT = "import time\nfrom tirx_harness.numsim.apart import start_cpu_limit\n"


def test_a_run_at_its_limit_of_processor_time_is_ended() -> None:
    with pytest.raises(ApartError, match="more than 1 seconds of processor time"):
        code = LIMIT + "start_cpu_limit()\nwhile True: pass"
        run_apart("builtins:exec", code, seconds=600, cpu_seconds=1)


def test_what_comes_before_the_limit_does_not_count() -> None:
    code = LIMIT + BURN + "start_cpu_limit()"
    assert run_apart("builtins:exec", code, seconds=600, cpu_seconds=1) is None


def test_time_without_work_does_not_count_against_processor_time() -> None:
    code = LIMIT + "start_cpu_limit()\ntime.sleep(3)"
    assert run_apart("builtins:exec", code, seconds=600, cpu_seconds=1) is None


def test_nothing_starts_without_time() -> None:
    with pytest.raises(ApartError, match="no time left"):
        run_apart("no_such_module:f", seconds=0)
