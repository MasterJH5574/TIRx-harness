"""Which copy of a block scale does ``tcgen05.mma`` read? Kernels, inputs and B200 results.

Every element of A and B is 1, so ``D[i, j] = K * SFA(i) * SFB(j)``. A kernel stores four columns
by 128 lanes of tensor memory for each scale operand, runs one MMA and copies D out lane by lane.
The B200 gave exactly ``expected`` for each of these kernels and cases, in two launches each: the
accumulators in lanes 32p to 32p+31 use only the scale cells in those lanes.
"""

import numpy as np

import tirx_kernels.tirx_lite as txl

ONE = {"fp8": 127, "fp4": 0x38}  # the code of scale 1: UE8M0, UE4M3
NAN = {"fp8": 0xFF, "fp4": 0x7F}
K = {"fp8": 32, "fp4": 64}
KERNELS = [
    (kind, ctas, m, n)
    for kind in ("fp8", "fp4")
    for ctas, m, n in ((1, 128, 128), (2, 256, 128), (2, 128, 256))
]
CASES = [
    "equal",
    "group_A",
    "lane_A",
    "group_B",
    "lane_B",
    *(f"copy{p}_{operand}" for operand in "AB" for p in range(4)),
    "nan_A",
]


def make_kernel(kind, ctas, m, n, sfa_columns="all"):
    """``sfa_columns`` selects which SFA columns a warp stores: all four, the one that the
    accumulators of a single CTA read in its lanes ("read"), or the next one ("unread")."""
    fp8 = kind == "fp8"
    launch = {"grid": ctas, "block": 128, **({"cluster": 2} if ctas == 2 else {})}
    mma = "mxf8f6f4.block_scale.scale_vec::1X" if fp8 else "mxf4nvf4.block_scale.scale_vec::4X"
    dtype, scale = ("float8_e4m3fn", "float8_e8m0fnu") if fp8 else ("float4_e2m1fn", "float8_e4m3fn")
    group = f"cta_group::{ctas}"

    @txl.kernel()
    def probe(
        scales: txl.Tensor((ctas, 2, 4, 128), "uint32"),
        out: txl.Tensor((ctas, 128, 128), "float32"),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(**launch))
        tid = txl.thread_id()
        warp = tid >> 5
        cta = txl.cuda.cluster_cta_id("x") if ctas == 2 else txl.int32(0)
        sync = txl.cuda.cluster_sync if ctas == 2 else txl.cuda.cta_sync
        smem = txl.smem_pool()
        slot = smem.alloc((1,), "uint32")
        bar = smem.pool.alloc((1,), "uint64", align=8)
        tiles = [
            smem.alloc((128, 128), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
            for _ in range(2)
        ]
        for i in range(32):  # every byte of both tiles is the same: the element 1
            for tile in tiles:
                txl.ptx.st.shared.u32(
                    tile.ptr_to(tid, i * 4), txl.uint32(0x38383838 if fp8 else 0x22222222)
                )
        taddr = txl.local_scalar("uint32")
        with txl.if_(tid == 0), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(1))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[f"tcgen05.alloc.{group}.sync.aligned.shared::cta.b32"](
                txl.address_of(slot[0]), txl.uint32(256)
            )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        sync()
        txl.ptx.ld.shared.u32(taddr, slot.ptr_to([0]))
        mine = taddr + txl.shift_left(txl.cast(warp * 32, "uint32"), txl.uint32(16))
        cells = txl.alloc_local((8,), "uint32")
        for operand in range(2):
            if operand == 0 and sfa_columns != "all":
                column = warp if sfa_columns == "read" else (warp + 1) & 3
                txl.ptx.ld.global_.u32(cells[0], scales.ptr_to([cta, 0, column, tid]))
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x1.b32"](
                    mine + 128 + txl.cast(column, "uint32"), cells[0]
                )
                continue
            for c in range(4):
                txl.ptx.ld.global_.u32(
                    cells[operand * 4 + c], scales.ptr_to([cta, operand, c, tid])
                )
            txl.ptx["tcgen05.st.sync.aligned.32x32b.x4.b32"](
                mine + 128 + 4 * operand, *[cells[operand * 4 + c] for c in range(4)]
            )
        txl.ptx.tcgen05.wait__st.sync.aligned()
        txl.ptx.tcgen05.fence__before_thread_sync()
        sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        idesc = txl.local_scalar("uint32")
        with txl.if_((tid == 0) & (cta == 0)), txl.then_():
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(idesc),
                d_dtype="float32",
                a_dtype=dtype,
                b_dtype=dtype,
                sfa_dtype=scale,
                sfb_dtype=scale,
                M=m,
                N=n,
                K=K[kind],
                trans_a=False,
                trans_b=False,
                n_cta_groups=ctas,
            )
            txl.ptx[f"tcgen05.mma.{group}.kind::{mma}"](
                taddr,
                tiles[0].mma_desc("k") + 0,
                tiles[1].mma_desc("k") + 0,
                idesc,
                taddr + 128,
                taddr + 132,
                txl.ptx.pred(txl.uint32(0)),
            )
            txl.ptx[f"tcgen05.commit.{group}.mbarrier::arrive::one.shared::cluster.b64"](
                bar.ptr_to([0])
            )
        with txl.if_(cta == 0), txl.then_():
            txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
        sync()
        txl.ptx.tcgen05.fence__after_thread_sync()
        acc = txl.alloc_local((128,), "float32")
        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x128.b32"](*[acc[k] for k in range(128)], mine)
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for j in range(128):
            txl.ptx.st.global_.f32(out.ptr_to([cta, tid, j]), acc[j])
        sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[f"tcgen05.relinquish_alloc_permit.{group}.sync.aligned"]()
            txl.ptx[f"tcgen05.dealloc.{group}.sync.aligned.b32"](taddr, txl.uint32(256))

    return getattr(probe, "func", probe)


def _read_cells(ctas, m):
    """(partition, column, lane in the partition) that each ``D[lane, j]`` reads, for A and B."""
    row, j = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    rows = m // ctas
    return (row // 32, row % rows // 32, row % 32), (row // 32, j // 32, j % 32)


def _codes(kind, ctas, m, case):
    """Scale codes ``[CTA, operand, column, lane]``."""
    out = np.full((ctas, 2, 4, 128), ONE[kind], np.int64)
    column, lane = np.meshgrid(np.arange(4), np.arange(128), indexing="ij")
    operand = "AB".find(case[-1])
    if case.startswith("group"):  # every partition and column its own value
        out[:, operand] = ONE[kind] - 8 + 4 * (lane // 32) + column
    elif case.startswith("lane"):
        out[:, operand] = ONE[kind] - 16 + lane % 32
    elif case.startswith("copy"):  # the copy in one partition doubled
        out[:, operand][:, :, lane[0] // 32 == int(case[4])] = ONE[kind] + (1 if kind == "fp8" else 8)
    elif case == "nan_A":  # in every cell that no accumulator reads
        used = np.zeros((4, 128), bool)
        partition, c, within = _read_cells(ctas, m)[0]
        used[c, 32 * partition + within] = True
        out[:, 0][:, ~used] = NAN[kind]
    return out


def _value(kind, code):
    code = code.astype(np.float64)
    if kind == "fp8":
        return 2.0 ** (code - 127)
    return np.where(code < 8, code / 8 * 2.0**-6, (1 + code % 8 / 8) * 2.0 ** (code // 8 - 7))


def make_arguments(kind, ctas, m, n, case):
    return {
        "scales": _codes(kind, ctas, m, case).astype(np.uint32) * np.uint32(0x01010101),
        "out": np.full((ctas, 128, 128), -1, np.float32),
    }


def expected(kind, ctas, m, n, case):
    """D as the B200 computed it."""
    scales = _value(kind, _codes(kind, ctas, m, case))
    out = np.float64(K[kind])
    for operand, (partition, column, lane) in enumerate(_read_cells(ctas, m)):
        out = out * scales[:, operand][:, column, 32 * partition + lane]
    return out.astype(np.float32)
