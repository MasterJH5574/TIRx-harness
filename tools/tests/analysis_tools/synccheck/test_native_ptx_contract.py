"""Instruction uses the PTX ISA leaves invalid or undefined are kernel findings.

Each case is one rule of the ISA, checked through the public Synccheck and
Racecheck: a typed ``ptx_contract_violation`` error, never an engine error,
and the valid form of the same kernel stays clean.

- shfl.sync (9.7.10.6): reading a lane outside the member mask is undefined.
- tcgen05.ld (9.7.18.8.3): every thread of the warp passes the same taddr.
- tcgen05.mma (9.7.18.2.1, Table 48): the descriptor's M x N must be a valid
  shape for the kind and CTA group.
- tcgen05.mma (9.7.18.5, 9.7.18.6.2): each issuing thread starts its own MMA,
  so threads issuing into one accumulator at once race.
- tcgen05.commit (9.7.18.12.1): a commit by several threads is several
  commits, one arrive-on per thread; that is valid and is modeled.
"""

from __future__ import annotations

import numpy as np
import pytest

from tirx_harness.numsim.checkers import _run_racecheck as racecheck
from tirx_harness.numsim.checkers import _run_synccheck as synccheck
from tvm_tirx.script import tirx as T
from tvm_tirx.tirx.layout import ComposeLayout, S, TileLayout

_F16_SMEM_LAYOUT = ComposeLayout(3, 1, 3, TileLayout(S[(128,)]))

# Instruction-descriptor N field (bits 17..22, N >> 3) for kind::f16, M=64.
_N_FIELD_SHIFT = 17
_N_FIELD_MASK = 0x3F << _N_FIELD_SHIFT


@T.function
def shuffle_outside_member_mask(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    value = T.local_scalar("int32")
    value = lane
    if lane < 16:
        # Lanes 0..15 name only themselves but read lanes 16..31.
        value = T.cuda.__shfl_xor_sync(T.uint32(0x0000FFFF), value, 16, 32)
    output[lane] = value


@T.function
def shuffle_inside_member_mask(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    value = T.local_scalar("int32")
    value = lane
    if lane < 16:
        value = T.cuda.__shfl_xor_sync(T.uint32(0x0000FFFF), value, 8, 32)
    output[lane] = value


@T.function
def tcgen05_mma_contract(
    mode: T.int32,
    n_field: T.uint32,
    a: T.Tensor((64, 16), "float16"),
    b: T.Tensor((8, 16), "float16"),
    output: T.Tensor((4, 32, 4), "float32"),
):
    # mode 0: one elected thread issues the MMA and commits (valid).
    # mode 1: every thread of warp 0 issues the same MMA (race on D).
    # mode 2: the load after the MMA passes a lane-varying taddr.
    # mode 3: as mode 2, behind a wait of lane 1 for the commit of lane 0.
    # n_field overrides the descriptor's N >> 3 (1 keeps N=8).
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    address = T.alloc_shared((1,), "uint32")
    barrier = T.alloc_shared((1,), "uint64")
    shared_a = T.alloc_shared((64, 16), "float16", layout=_F16_SMEM_LAYOUT)
    shared_b = T.alloc_shared((8, 16), "float16", layout=_F16_SMEM_LAYOUT)
    registers = T.alloc_local((4,), "uint32")
    instruction_descriptor: T.uint32
    descriptor_a: T.uint64
    descriptor_b: T.uint64

    if warp == 0 and lane == 0:
        for i, j in T.grid(64, 16):
            shared_a[i, j] = a[i, j]
        for i, j in T.grid(8, 16):
            shared_b[i, j] = b[i, j]
    if warp == 0:
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(T.address_of(address[0]), 32)
        if lane == 0:
            T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()

    if warp == 0 and (lane == 0 or mode == 1):
        T.cuda.tcgen05.encode_instr_descriptor(
            T.address_of(instruction_descriptor),
            d_dtype="float32",
            a_dtype="float16",
            b_dtype="float16",
            M=64,
            N=8,
            K=16,
            trans_a=False,
            trans_b=False,
            n_cta_groups=1,
        )
        instruction_descriptor = (instruction_descriptor & T.uint32(~_N_FIELD_MASK & 0xFFFFFFFF)) | (
            n_field << T.uint32(_N_FIELD_SHIFT)
        )
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(descriptor_a), T.address_of(shared_a[0, 0]), ldo=16, sdo=16, swizzle=1
        )
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(descriptor_b), T.address_of(shared_b[0, 0]), ldo=16, sdo=16, swizzle=1
        )
        T.ptx["tcgen05.mma.cta_group::1.kind::f16"](
            address[0],
            descriptor_a,
            descriptor_b,
            instruction_descriptor,
            0,
            0,
            0,
            0,
            T.ptx.pred(T.uint32(0)),
        )
    if warp == 0 and lane == 1 and mode == 3:
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    if warp == 0 and lane == 0:
        T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
            T.address_of(barrier[0])
        )
    if warp == 0:
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    T.cuda.cta_sync()

    # In modes 2 and 3 odd lanes pass the next column.
    column = T.cast(lane % 2, "uint32") * T.cast(mode >= 2, "uint32")
    T.ptx["tcgen05.ld.sync.aligned.16x256b.x1.b32"](
        registers[0], registers[1], registers[2], registers[3], address[0] + column
    )
    T.ptx.tcgen05.wait__ld.sync.aligned()
    for register in T.unroll(4):
        output[warp, lane, register] = T.reinterpret(registers[register], ty="float32")
    T.cuda.cta_sync()

    if warp == 0:
        T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(address[0], 32)
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()


@T.function
def warp_wide_commit(write_after_commit: T.int32, data: T.Tensor((1,), "int32"), output: T.Tensor((1,), "int32")):
    # Every thread of warp 0 commits (no prior tcgen05 work); the barrier
    # expects all 32 arrive-ons. Lane 31 writes data before (or after) its own
    # commit; warp 1 reads it after the phase completes.
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    barrier = T.alloc_shared((1,), "uint64")
    if warp == 0 and lane == 0:
        T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 32)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if warp == 0:
        if lane == 31 and write_after_commit == 0:
            data[0] = T.int32(7)
        T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
            T.address_of(barrier[0])
        )
        if lane == 31 and write_after_commit != 0:
            data[0] = T.int32(7)
    else:
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
        if lane == 0:
            output[0] = data[0]


def _mma_inputs(mode: int, n_field: int = 1) -> dict:
    return {
        "mode": np.int32(mode),
        "n_field": np.uint32(n_field),
        "a": np.zeros((64, 16), np.float16),
        "b": np.zeros((8, 16), np.float16),
        "output": np.zeros((4, 32, 4), np.float32),
    }


def _contract_error(report) -> str:
    assert report.verdict == "error", report.format()
    kinds = {finding.kind for finding in report.findings if finding.status == "error"}
    assert kinds == {"ptx_contract_violation"}, report.format()
    return report.format()


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_shuffle_from_outside_the_member_mask_is_a_finding(tmp_path, check):
    report = check(shuffle_outside_member_mask, inputs={"output": np.zeros(32, np.int32)}, cache_dir=tmp_path)
    assert "which is not in the member mask 0x0000ffff" in _contract_error(report)
    clean = check(shuffle_inside_member_mask, inputs={"output": np.zeros(32, np.int32)}, cache_dir=tmp_path)
    assert clean.verdict == "clean", clean.format()


def test_valid_mma_control_is_clean(tmp_path):
    for check in (synccheck, racecheck):
        report = check(tcgen05_mma_contract, inputs=_mma_inputs(0), cache_dir=tmp_path)
        assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_mma_issued_by_every_thread_into_one_accumulator_is_a_finding(tmp_path, check):
    report = check(tcgen05_mma_contract, inputs=_mma_inputs(1), cache_dir=tmp_path)
    text = _contract_error(report)
    assert "tcgen05.mma is issued by 32 threads of one warp at once" in text


@pytest.mark.parametrize("check", [synccheck, racecheck])
@pytest.mark.parametrize("mode", [2, 3])
def test_lane_varying_tcgen05_ld_address_is_a_finding(tmp_path, check, mode):
    # In mode 3 a build that runs the warp as one task stops at the wait; the
    # report still names the address, not a deadlock.
    report = check(tcgen05_mma_contract, inputs=_mma_inputs(mode), cache_dir=tmp_path)
    assert "tcgen05.ld taddr differs across the warp" in _contract_error(report)


@pytest.mark.parametrize("check", [synccheck, racecheck])
def test_invalid_mma_shape_is_a_finding(tmp_path, check):
    # M=64 allows N up to 256; N=264 (field 33) is outside Table 48.
    report = check(tcgen05_mma_contract, inputs=_mma_inputs(0, n_field=33), cache_dir=tmp_path)
    assert "encodes M=64, N=264, which is not a valid shape" in _contract_error(report)


def test_commit_by_every_thread_arrives_once_per_thread(tmp_path):
    inputs = {"write_after_commit": np.int32(0), "data": np.zeros(1, np.int32), "output": np.zeros(1, np.int32)}
    for check in (synccheck, racecheck):
        report = check(warp_wide_commit, inputs=dict(inputs), cache_dir=tmp_path)
        assert report.verdict == "clean", report.format()


def test_commit_by_every_thread_releases_only_each_thread_s_prior_writes(tmp_path):
    inputs = {"write_after_commit": np.int32(1), "data": np.zeros(1, np.int32), "output": np.zeros(1, np.int32)}
    report = racecheck(warp_wide_commit, inputs=inputs, cache_dir=tmp_path)
    assert report.verdict == "error", report.format()
    assert any(finding.kind == "data_race" for finding in report.findings), report.format()
