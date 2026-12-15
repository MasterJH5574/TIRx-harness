"""TIRx expressions whose value is fixed by the C that CUDA code generation prints.

- ``bool + bool`` keeps dtype bool in TIRx, but code generation prints the C
  expression ``(a + b)``, whose operands C promotes to ``int``: the sum is 0, 1
  or 2 where it is used inline (a ``Cast`` or a comparison), and C's
  conversion to bool (nonzero) where it is bound to a ``bool`` variable.
- ``if_then_else`` with branches of another integer dtype than its result:
  code generation assigns each branch to a result variable of the call's
  dtype, so each branch takes the integer conversion a ``Cast`` performs.
- A shared-memory instruction in a kernel with no shared memory receives an
  address no shared-memory view can hold; that is a kernel finding, not a
  transpile failure.
"""


import numpy as np

import tirx_kernels.tirx_lite as txl
from tirx_harness import numsim
from tirx_harness.numsim.checkers import _run_racecheck as racecheck
from tirx_harness.numsim.checkers import _run_synccheck as synccheck
from tvm_tirx.script import tirx as T


@T.function
def boolean_sums(bounds: T.Tensor((2,), "int32"), output: T.Tensor((32, 2), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tid = T.cuda.thread_idx("x")
    # bool + bool bound to a bool variable (``bool group = a + b;``), then used as an int.
    group = (bounds[0] <= tid) + (bounds[1] <= tid)
    output[tid, 0] = group * 10
    # bool + bool compared with an int, as a two-sided window test.
    if (tid >= 4) + (tid <= 20) == 2:
        output[tid, 1] = 1
    else:
        output[tid, 1] = 0


@txl.kernel()
def mixed_branch_select(X: txl.Tensor((32,), "uint32"), Q: txl.Tensor((32,), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    t = txl.thread_id()
    e = txl.local_scalar("uint32")
    txl.ptx.ld.global_.b32(e, X.ptr_to([t]))
    # The inner calls are int32; e + int32 is uint32; the outer call is int32.
    value = txl.if_then_else(
        e == 0,
        txl.if_then_else(t > 3, 1, 0),
        e + txl.if_then_else(t != 0, 1, 0),
    )
    out = txl.local_scalar("int32")
    txl.assign(out, value)
    txl.ptx.st.global_.b32(Q.ptr_to([t]), out)


@txl.kernel()
def ldmatrix_from_global(
    A: txl.Tensor((16, 16), "bfloat16"),
    C: txl.Tensor((32, 4), "uint32"),
):
    # No shared memory is declared; ldmatrix reads shared memory only.
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    lane = txl.lane_id()
    a0 = txl.local_scalar("uint32")
    a1 = txl.local_scalar("uint32")
    a2 = txl.local_scalar("uint32")
    a3 = txl.local_scalar("uint32")
    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.b16(a0, a1, a2, a3, txl.ptx.addr(A.ptr_to([0, 0]), (lane % 16) * 32))
    txl.ptx.st.global_.b32(C.ptr_to([lane, 0]), a0)


def test_boolean_sums_are_c_ints(tmp_path):
    bounds = np.array([8, 16], np.int32)
    module = numsim.transpile(boolean_sums, cache_dir=tmp_path)
    inputs = {"bounds": bounds, "output": np.zeros((32, 2), np.int32)}
    output = numsim.Engine().run(module, inputs, outputs=("output",)).outputs["output"]
    tid = np.arange(32)
    np.testing.assert_array_equal(output[:, 0], (((bounds[0] <= tid).astype(int) + (bounds[1] <= tid)) != 0) * 10)
    np.testing.assert_array_equal(output[:, 1], ((tid >= 4) & (tid <= 20)).astype(int))
    for check in (synccheck, racecheck):
        report = check(boolean_sums, inputs={"bounds": bounds, "output": np.zeros((32, 2), np.int32)},
                       cache_dir=tmp_path)
        assert report.verdict == "clean", report.format()


def test_mixed_integer_branches_convert_to_the_result_dtype(tmp_path):
    func = getattr(mixed_branch_select, "func", mixed_branch_select)
    x = np.array([0, 0, 0, 0, 0, 0xFFFFFFFF, 7, 0xFFFFFFFE] * 4, np.uint32)
    module = numsim.transpile(func, cache_dir=tmp_path)
    output = numsim.Engine().run(module, {"X": x, "Q": np.zeros(32, np.int32)}, outputs=("Q",)).outputs["Q"]
    t = np.arange(32)
    inner = np.where(t != 0, 1, 0).astype(np.uint64)
    # The false branch is computed in uint32 and assigned to an int32.
    wrapped = ((x.astype(np.uint64) + inner) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
    expected = np.where(x == 0, np.where(t > 3, 1, 0), wrapped).astype(np.int32)
    np.testing.assert_array_equal(output, expected)


def test_shared_instruction_without_shared_memory_is_a_finding(tmp_path):
    func = getattr(ldmatrix_from_global, "func", ldmatrix_from_global)
    inputs = {"A": np.zeros((16, 16), np.uint16), "C": np.zeros((32, 4), np.uint32)}
    for check in (synccheck, racecheck):
        report = check(func, inputs=dict(inputs), cache_dir=tmp_path)
        assert report.verdict == "error", report.format()
        kinds = {finding.kind for finding in report.findings if finding.status == "error"}
        assert kinds and kinds <= {"ptx_contract_violation", "oob"}, report.format()
