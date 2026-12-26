"""A caller that stops a check can read from a file what the check was doing."""

from __future__ import annotations

import json
import os
import re
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from tirx_harness import numsim, racecheck
from tirx_harness.numsim import position
from tirx_harness.numsim.apart import ApartError, run_apart
from tvm_tirx.script import tirx as T

ROUNDS = 400_000


@T.function
def long_loop(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    for _outer in T.serial(3):
        for iteration in T.serial(ROUNDS):
            output[lane] = iteration


def line_of(text: str) -> int:
    lines = Path(__file__).read_text().splitlines()
    return next(i for i, line in enumerate(lines, 1) if line.strip() == text)


@pytest.fixture
def board(tmp_path, monkeypatch):
    path = tmp_path / "position"
    path.write_bytes(bytes(position.LINES_OFFSET))
    with path.open("r+b") as file:
        file.seek(position.CALLER_OFFSET)
        file.write(json.dumps({"source": os.path.realpath(__file__)}).encode() + b"\n")
    monkeypatch.setenv(position.FILE_ENV, str(path))
    return path


def engine_part(path: Path):
    return json.loads(path.read_bytes()[: position.CALLER_OFFSET].partition(b"\n")[0])


def source_lines(path: Path, operation: int) -> tuple[int, int]:
    data = path.read_bytes()[position.LINES_OFFSET :]
    assert operation < struct.unpack_from("I", data)[0]
    return struct.unpack_from("2I", data, 4 + 8 * operation)


def test_a_running_launch_keeps_its_places_in_the_file(board) -> None:
    # In a process of its own: an engine opens the file once, and other tests set no file.
    child = os.fork()
    if child == 0:
        code = 1
        try:
            run_and_watch(board)
            code = 0
        except BaseException:
            import traceback

            traceback.print_exc()
        finally:
            os._exit(code)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


def run_and_watch(board: Path) -> None:
    seen = []
    module = numsim.transpile(long_loop)
    assert engine_part(board) == {"building": True}
    done = threading.Event()

    def watch():
        while not done.is_set():
            seen.append(engine_part(board))
            time.sleep(0.05)

    thread = threading.Thread(target=watch)
    thread.start()
    result = numsim.Engine().run(module, {"output": np.zeros(32, np.int32)}, outputs=["output"])
    done.set()
    thread.join()
    assert (result.outputs["output"] == ROUNDS - 1).all()
    assert engine_part(board) == {"ended": True}
    places = [part["on"][0] for part in seen if part.get("on")]
    assert len(places) > 3
    outer, inner = line_of("for _outer in T.serial(3):"), line_of("for iteration in T.serial(ROUNDS):")
    reached = []
    for operation, loops in places:
        assert source_lines(board, operation)[0] in (inner, inner + 1, outer)
        assert [source_lines(board, site)[0] for site, _ in loops] == [outer, inner][: len(loops)]
        if len(loops) == 2:
            reached.append((loops[0][1], loops[1][1]))
    assert reached == sorted(reached) and reached[-1] > reached[0]


def test_the_file_changes_no_result(board, monkeypatch, tmp_path) -> None:
    def report():
        return racecheck(vector_store, {"output": np.zeros(32, np.int32)}).to_dict()

    first = report()
    monkeypatch.delenv(position.FILE_ENV)
    second = report()
    monkeypatch.setenv(position.FILE_ENV, str(tmp_path / "missing"))
    third = report()
    assert first["verdict"] == second["verdict"] == third["verdict"] == "clean"
    assert first["findings"] == second["findings"] == third["findings"]


@T.function
def vector_store(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    output[lane] = lane


def test_a_process_of_its_own_that_was_stopped_leaves_no_place(board) -> None:
    with board.open("r+b") as file:
        file.write(b'{"on":[[1,[]]]}\n')
    with pytest.raises(ApartError):
        run_apart("time:sleep", 60, seconds=0.5)
    assert engine_part(board) == {"ended": True}


def test_the_layout_is_the_engines() -> None:
    engine = Path(numsim.__file__).parent / "engine-rs" / "src" / "position.rs"
    text = engine.read_text()
    assert int(re.search(r"FILE_BYTES: usize = (\d+)", text)[1]) == position.CALLER_OFFSET
    assert re.search(r'FILE_ENV: &str = "(\w+)"', text)[1] == position.FILE_ENV
