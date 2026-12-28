"""A blocked ``mbarrier`` wait says how many phases of the barrier have completed.

Its arrival counts are those of one phase: "1/1" after nineteen phases reads as
one arrive in all.
"""

import numpy as np
import pytest

from tirx_harness import numsim
from tirx_harness.numsim.checkers import _run_synccheck
from tvm_tirx.script import tirx as T


@T.function
def kernel(
    rounds: T.int32, arrivals: T.int32, extra: T.int32, output: T.Tensor((1,), "uint32")
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    barrier = T.alloc_shared((1,), "uint64")
    if T.cuda.lane_id() == 0:
        T.ptx.mbarrier.init.shared.b64(barrier.ptr_to([0]), T.Cast("uint32", arrivals))
        for k in T.serial(rounds):
            for _ in T.serial(arrivals):
                T.ptx.mbarrier.arrive.shared.b64(barrier.ptr_to([0]))
            T.cuda.mbarrier_wait(barrier.ptr_to([0]), k % 2)
        for _ in T.serial(extra):
            T.ptx.mbarrier.arrive.shared.b64(barrier.ptr_to([0]))
        T.cuda.mbarrier_wait(barrier.ptr_to([0]), rounds % 2)
        output[0] = 1


@pytest.mark.parametrize(
    ("rounds", "arrivals", "extra", "counts"),
    (
        (0, 1, 0, "arrival_count=0/1"),
        (3, 1, 0, "arrival_count=1/1"),  # those of the third phase: nothing began the next
        (3, 2, 1, "arrival_count=1/2"),  # those of the fourth
    ),
)
def test_a_blocked_wait_counts_the_completed_phases(rounds, arrivals, extra, counts):
    inputs = {
        "rounds": rounds,
        "arrivals": arrivals,
        "extra": extra,
        "output": np.zeros(1, np.uint32),
    }
    expected = f"{counts}, transactions=0/0, completed_phases={rounds}"
    error = _run_synccheck(kernel, inputs=inputs).to_dict()["native"]["execution_error"]
    assert expected in error["blocked_operations"][0]["description"], error
    with pytest.raises(numsim.NumSimExecutionError) as raised:
        numsim.Engine().run(numsim.transpile(kernel), inputs)
    assert expected in str(raised.value)
