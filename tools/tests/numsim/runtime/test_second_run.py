"""The limits of the second run after a deadlock."""

from __future__ import annotations

import time

import pytest

from tirx_harness.numsim import second_run
from tirx_harness.numsim.apart import ApartError


@pytest.fixture(autouse=True)
def _no_caller(monkeypatch) -> None:
    for name in second_run._CALLER_LIMITS:
        monkeypatch.delenv(name, raising=False)


def test_processor_time_grows_with_the_first_run() -> None:
    least = second_run.limits(0.0)["cpu_seconds"]
    assert second_run.limits(1.0)["cpu_seconds"] == least
    assert second_run.limits(10 * least)["cpu_seconds"] > 10 * least


@pytest.mark.parametrize("name", second_run._CALLER_LIMITS)
@pytest.mark.parametrize("left, expected", [(600, 300), (100, 40), (50, -10)])
def test_the_caller_keeps_time_for_its_result(name, left, expected, monkeypatch) -> None:
    monkeypatch.setenv(name, f"600 {time.time() + left}")
    assert second_run.limits(1.0)["seconds"] == pytest.approx(expected, abs=2)


def test_the_first_of_two_limits_counts(monkeypatch) -> None:
    monkeypatch.setenv("TIRX_GATE_LIMIT", f"1800 {time.time() + 1800}")
    monkeypatch.setenv("TIRX_COMMAND_LIMIT", f"900 {time.time() + 400}")
    assert second_run.limits(1.0)["seconds"] == pytest.approx(200, abs=2)


@pytest.mark.parametrize("told", ["", "600", "600 soon"])
def test_a_limit_nobody_can_read_is_none(told, monkeypatch) -> None:
    monkeypatch.setenv("TIRX_GATE_LIMIT", told)
    assert second_run.limits(1.0)["seconds"] == second_run._SECONDS_WITHOUT_LIMIT


def test_a_run_that_never_started_is_not_said_to_have_run() -> None:
    error = ApartError("it did not start: OSError: /tmp/x", "it could not start", started=False)
    said = second_run.without_result(error)
    assert said.startswith("The simulator did not run the kernel again") and "/tmp" not in said
