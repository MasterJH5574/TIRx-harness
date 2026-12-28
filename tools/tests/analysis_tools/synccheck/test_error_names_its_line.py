"""An error that stops the simulation names the kernel line that raised it."""

import json
from pathlib import Path

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tirx_harness import numsim
from tirx_harness.numsim.checkers import _run_synccheck
from tvm_tirx.script import tirx as T

_LINES = Path(__file__).read_text().splitlines()
# Text that looks like the generated code the line is added to.
_MESSAGE = 'lane 7 fails "\\" (why)? return Err(this)?'


@T.function
def kernel(case: T.int32, zero: T.int32, output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    full: T.let = T.uint32(0xFFFFFFFF)
    lane = T.cuda.lane_id()
    word = T.alloc_local((8,), "uint32")
    flag = T.alloc_local((1,), "uint32")
    policy = T.alloc_local((1,), "uint64")
    for index in T.unroll(8):
        word[index] = 1
    if lane < 8:
        if case == 0:
            T.ptx.shfl_sync.idx.b32(word[0], word[1], T.uint32(0), T.uint32(31), full)  # shfl
        if case == 1:
            T.ptx.elect_sync(word[0], flag[0], full)  # elect
        if case == 2:
            T.cuda.warp_sync()  # bar.warp
        if case == 3:
            T.cuda.cta_sync()  # bar.sync
        if case == 4:
            T.ptx.vote_sync.any.pred(flag[0], lane == 0, full)  # vote
        if case == 5:
            T.ptx.match.any.sync.b32(word[0], word[1], full)  # match
        if case == 6:
            T.ptx.redux_sync.add.u32(word[0], word[1], full)  # redux
        if case == 7:
            T.ptx.movmatrix.sync.aligned.m8n8.trans.b16(word[0], word[1])  # movmatrix
        if case == 8:
            T.ptx.tcgen05.wait__ld.sync.aligned()  # tcgen05.wait
        if case == 9:
            T.ptx.createpolicy.fractional.L2__evict_last.b64(policy[0], T.float32(2))  # register
        if case == 10:
            word[0] = T.Cast("uint32", lane // zero)  # division
        if case == 11:
            T.assert_(lane < 7, _MESSAGE)  # assertion
        if case == 12:
            T.ptx.discard.global_.L2(output.ptr_to([1]))  # discard
        if case == 13:
            T.cuda.trap_when_assert_failed(lane < 7)  # trap
    output[lane] = word[0]


_CASES = (
    ("shfl", "warp_collective_divergence"),
    ("elect", "warp_collective_divergence"),
    ("bar.warp", "warp_collective_divergence"),
    ("bar.sync", "warp_collective_divergence"),
    ("vote", "warp_collective_divergence"),
    ("match", "warp_collective_divergence"),
    ("redux", "warp_collective_divergence"),
    ("movmatrix", "warp_collective_divergence"),
    ("tcgen05.wait", "warp_collective_divergence"),
    ("register", None),
    ("division", None),
    ("assertion", None),
    ("discard", None),
    ("trap", None),
)


@pytest.mark.parametrize("case", range(len(_CASES)), ids=[name for name, _ in _CASES])
def test_a_failing_instruction_names_its_line(case):
    name, kind = _CASES[case]
    inputs = {"case": case, "zero": 0, "output": np.zeros(32, np.uint32)}
    report = _run_synccheck(kernel, inputs=inputs)
    error = report.to_dict()["native"]["execution_error"]
    if kind is not None:
        assert error["kind"] == kind
    if name == "assertion":
        assert json.dumps(_MESSAGE) in error["message"]  # as TIRx prints it
    line = error["operation"]["source"]["source_span"]["line"]
    assert _LINES[line - 1].endswith(f"# {name}"), error


@txl.kernel()
def call_as_value(output: txl.Tensor((32,), "uint32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    lane = txl.lane_id()

    def elected():
        return txl.cuda.elect_sync() != txl.uint32(0)

    with txl.if_(lane < 8), txl.then_():
        with txl.if_(elected()), txl.then_():  # elect as value
            txl.ptx.st.global_.u32(output.ptr_to([lane]), txl.uint32(1))


def test_a_call_used_as_a_value_names_the_line_of_its_statement():
    # TIRx-lite gives such a call no source location of its own.
    report = _run_synccheck(call_as_value.func, inputs={"output": np.zeros(32, np.uint32)})
    source = report.to_dict()["native"]["execution_error"]["operation"]["source"]
    assert source["op_name"] == "tirx.cuda.elect_sync"
    assert _LINES[source["source_span"]["line"] - 1].endswith("# elect as value")


@T.function
def disagreeing_masks(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    word = T.alloc_local((1,), "uint32")
    own: T.let = T.uint32(1) << T.Cast("uint32", lane)
    T.ptx.shfl_sync.idx.b32(word[0], T.Cast("uint32", lane), T.uint32(0), T.uint32(31), own)
    output[lane] = word[0]


def test_disagreeing_member_masks_are_the_whole_reason():
    module = numsim.transpile(disagreeing_masks)
    with pytest.raises(numsim.NumSimExecutionError) as error:
        numsim.Engine().run(module, {"output": np.zeros(32, np.uint32)})
    reason = "shfl.sync participant masks disagree: lane 1 has 0x00000002, expected 0x00000001"
    assert str(error.value).splitlines()[0].endswith(reason)
