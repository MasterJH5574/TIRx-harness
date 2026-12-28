"""Several threads that set up one mbarrier.

``mbarrier.init`` writes a fixed value, so on a B200 the same init again is
harmless as long as every init finished before the first use of the barrier.
The checkers accept exactly that: the same count, no use in between, and every
init ordered before the first use by synchronization, whichever warp ran first.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import racecheck, synccheck
from tvm_tirx.ir import PtrType
from tvm_tirx.ir.type import PrimType
from tvm_tirx.script import tirx as T

CHECKERS = pytest.mark.parametrize("checker", [synccheck, racecheck])
AGAIN = "mbarrier_reinit_without_inval"
UNORDERED = "mbarrier_init_not_happens_before_use"
SYNC = "T.cuda.cta_sync()"
ARRIVE = "T.ptx.mbarrier.arrive.shared.b64(a.ptr_to([0]))"
INVAL = "T.ptx.mbarrier.inval.shared.b64(a.ptr_to([0]))"
TEST = "T.ptx.mbarrier.test_wait.parity.shared.b64(done[0], a.ptr_to([0]), T.uint32(0))"
STORE = "a[0] = T.uint64(0)"
EXPECT = "T.ptx.mbarrier.expect_tx.shared.b64(a.ptr_to([0]), 16)"
COPY = (
    'T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"]'
    "(big.ptr_to([0]), output.ptr_to([0]), 16, a.ptr_to([0]))"
)


def _init(count: int = 1) -> str:
    return f"T.ptx.mbarrier.init.shared.b64(a.ptr_to([0]), {count})"


def _wait(phase: int) -> str:
    return f"T.cuda.mbarrier_wait(a.ptr_to([0]), {phase})"


def _kernel(*steps):
    """One block of two warps; a step is a statement of all threads or
    ``(thread, statements)``."""
    body = ""
    for step in steps:
        if isinstance(step, str):
            body += f"    {step}\n"
        else:
            body += f"    if tid == {step[0]}:\n"
            body += "".join(f"        {line}\n" for line in step[1])
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((4,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    tid = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    slot = T.alloc_shared((1,), "int32")
    big = T.alloc_shared((4,), "int32", align=16)
    a = T.alloc_shared((1,), "uint64")
    done = T.alloc_local((1,), "uint32")
{body}""",
        {"T": T},
    )


def _kinds(checker, function):
    report = checker(function, {"output": np.zeros(4, dtype=np.int32)})
    kinds = {finding.kind for finding in report.findings}
    assert report.verdict == ("error" if kinds else "clean"), report.findings
    return kinds


FENCE = (0, ["T.ptx.fence.mbarrier_init.release.cluster()"])
USE = [(32, ["slot[0] = 7", ARRIVE]), (0, [_wait(0), "output[0] = slot[0]"])]


@CHECKERS
@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([_init(), FENCE, SYNC, *USE], id="fence"),
        pytest.param([_init(), SYNC, *USE], id="no_fence"),
        # The usual ring: the producer first waits for the phase before the first.
        pytest.param([_init(), SYNC, (0, [_wait(1), ARRIVE, _wait(0)])], id="wait_first"),
        pytest.param([(0, [_init()]), SYNC, (32, [_init()]), SYNC, *USE], id="one_by_one"),
        pytest.param(
            [_init(), SYNC, (0, [ARRIVE, _wait(0), INVAL]), SYNC, _init(), SYNC, *USE],
            id="new_lifetime",
        ),
        pytest.param([(0, [STORE]), SYNC, _init(), SYNC, *USE], id="store_before"),
        pytest.param(
            [(0, [_init()]), (5, [_init()]), (33, [_init()]), SYNC, *USE], id="single_lanes"
        ),
        pytest.param(
            [_init(), SYNC, (32, [EXPECT, COPY, ARRIVE]), (0, [_wait(0), "slot[0] = big[1]"])],
            id="bulk_copy",
        ),
    ],
)
def test_the_same_init_before_the_first_use_is_clean(checker, steps) -> None:
    assert _kinds(checker, _kernel(*steps)) == set()


@CHECKERS
@pytest.mark.parametrize(
    "use", [ARRIVE, _wait(1), TEST, EXPECT], ids=["arrive", "wait", "test", "expect_tx"]
)
def test_every_init_must_be_ordered_before_the_first_use(checker, use) -> None:
    """The warps run one after the other. If the first one uses the barrier, the
    other init comes too late; if the last one does, every init ran early, and
    only the missing order is wrong."""
    kinds = []
    for user in (0, 32):
        (kind,) = _kinds(checker, _kernel(_init(), (user, [use])))
        assert kind == UNORDERED or kind.startswith("mbarrier_reinit_")
        kinds.append(kind)
    assert UNORDERED in kinds


@CHECKERS
@pytest.mark.parametrize(
    "before, count, kind",
    [
        pytest.param([_init(1)], 2, AGAIN, id="other_count"),
        pytest.param([_init(2), ARRIVE], 2, "mbarrier_reinit_while_active", id="after_an_arrival"),
        pytest.param([_init(1), ARRIVE, _wait(0)], 1, AGAIN, id="after_a_phase"),
        pytest.param([_init(1), _wait(1)], 1, AGAIN, id="after_a_wait"),
        pytest.param([_init(1), TEST], 1, AGAIN, id="after_a_test"),
        pytest.param([STORE, _init(1), STORE], 1, AGAIN, id="after_a_store"),
    ],
)
def test_a_changed_or_used_barrier_is_not_set_up_again(checker, before, count, kind) -> None:
    assert _kinds(checker, _kernel((0, before), SYNC, (32, [_init(count)]))) == {kind}


def _two_blocks(sync: str):
    """Both warps of each block set up its barrier; block 0 signals block 1."""
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((4,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=64, cluster=2))
    cta = T.cuda.cluster_cta_id("x")
    tid = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    barrier = T.alloc_shared((1,), "uint64")
    bits = T.alloc_local((1,), "uint64")
    T.ptx.mapa.u64(bits[0], barrier.ptr_to([0]), T.uint32(1))
    remote: T.let[
        T.Var(name="remote", ty=PtrType(PrimType("uint64"), "shared"))
    ] = T.reinterpret(bits[0], ty=PtrType(PrimType("uint64"), "shared"))
    T.ptx.mbarrier.init.shared.b64(barrier.ptr_to([0]), 1)
    {sync}
    if (cta == 0) and (tid == 0):
        T.ptx.mbarrier.arrive.expect_tx.shared__cluster.b64(remote, 0)
    if (cta == 1) and (tid == 32):
        T.cuda.mbarrier_wait(barrier.ptr_to([0]), 0)
""",
        {"T": T, "PtrType": PtrType, "PrimType": PrimType},
    )


@CHECKERS
def test_a_remote_arrival_needs_the_cluster_sync(checker) -> None:
    assert _kinds(checker, _two_blocks("T.cuda.cluster_sync()")) == set()
    kinds = _kinds(checker, _two_blocks("T.cuda.cta_sync()"))
    assert kinds and all(kind.startswith("mbarrier_") for kind in kinds), kinds
