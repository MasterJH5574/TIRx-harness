"""``view.data`` points at the view, not at the storage it is cut from.

TIRx lowers ``view.data`` to the pointer the view was declared with, so two
arrays of one shared-memory pool have different ``.data``. An access through it
must read, write and be checked at the same bytes as ``view.ptr_to([0])``.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tests.numsim.support.execution import with_cuda_arch
from tirx_harness import racecheck, synccheck
from tirx_harness.numsim import Engine, transpile
from tvm_tirx.script import tirx as T

# Two pool arrays of 32 float32: `a` at byte 0 and `b` at byte 128.
POOL = """
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    a = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
    )
    b = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {start}, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
    )
"""


def _kernel(body: str, start: str = "128"):
    lines = "\n".join(f"    {line}" for line in body.strip().splitlines())
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(n: T.int32, source: T.Tensor((64,), "float32"), output: T.Tensor((64,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=256))
    lane = T.cuda.lane_id()
{POOL.format(start=start)}
{lines}
""",
        {"T": T},
    )


def _st(view: str, index: str, value: str) -> str:
    """Store ``value`` in ``view[index]`` through ``view.data``."""
    in_global = view in ("output", "tail")
    scope, space = ("global", "global_") if in_global else ("shared.dyn", "shared")
    pointer = f'T.ptr_byte_offset({view}.data, ({index}) * 4, ty=T.Ptr("float32", "{scope}"))'
    return f"T.ptx.st.{space}.f32({pointer}, {value})"


def _inputs():
    return {
        "n": 4,
        "source": np.arange(1, 65, dtype=np.float32),
        "output": np.zeros(64, dtype=np.float32),
    }


# Different lanes write a[i] and b[i]: one byte range only if `.data` loses the view's start.
SEPARATE = f"""
{_st("a", "lane", "source[lane]")}
{_st("b", "31 - lane", "source[32 + lane]")}
T.cuda.cta_sync()
output[lane] = a[lane]
output[32 + lane] = b[31 - lane]
"""

# Lane i writes b[i] and, through `.data`, b[i + 1]: a race inside b.
HIDDEN_RACE = f"""
b[lane] = source[lane]
{_st("b", "(lane + 1) % 32", "source[32 + lane]")}
T.cuda.cta_sync()
output[lane] = b[lane]
"""


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_two_pool_arrays_written_through_data_keep_their_values(start, tmp_path) -> None:
    module = transpile(_kernel(SEPARATE, start), cache_dir=tmp_path)
    result = Engine().run(module, _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])


@pytest.mark.parametrize("start", ["128", "n * 32"])
@pytest.mark.parametrize("checker", [racecheck, synccheck])
def test_two_pool_arrays_written_through_data_do_not_overlap(checker, start) -> None:
    assert checker(_kernel(SEPARATE, start), _inputs()).verdict == "clean"


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_a_race_through_data_of_an_offset_view_is_found(start) -> None:
    report = racecheck(_kernel(HIDDEN_RACE, start), _inputs())
    assert report.verdict == "error"
    assert {finding.kind for finding in report.findings} == {"data_race"}
    # b starts at byte 128: every overlap lies inside it.
    for finding in report.findings:
        assert 128 <= finding.details["overlap"]["byte_offset"] < 256


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_an_element_pointer_reaches_a_view_beside_one_of_its_size(start, tmp_path) -> None:
    function = _kernel(
        """
a[lane] = source[lane]
T.ptx.st.shared.f32(b.ptr_to([31 - lane]), source[32 + lane])
T.cuda.cta_sync()
output[lane] = a[lane]
output[32 + lane] = b[31 - lane]
""",
        start,
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    assert racecheck(function, _inputs()).verdict == "clean"


def test_data_of_a_view_of_a_parameter_starts_at_the_view(tmp_path) -> None:
    function = _kernel(
        f"""
tail = T.decl_tensor(
    T.ptr_byte_offset(output.data, 128, ty=T.Ptr("float32", "global")),
    ty_args=[T.Tensor((32,), "float32", scope="global")],
)
{_st("output", "lane", "source[lane]")}
{_st("tail", "31 - lane", "source[63 - lane]")}
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    assert racecheck(function, _inputs()).verdict == "clean"


def test_barriers_addressed_through_data_are_separate() -> None:
    # One arrival completes `ready`; `full` needs two. Both start at their own 8 bytes.
    function = tvm_tirx.script.from_source(
        """@T.function
def kernel(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=16))
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    ready = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint64", scope="shared.dyn")],
    )
    full = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 8, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint64", scope="shared.dyn")],
    )
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(ready.data, 1)
        T.ptx.mbarrier.init.shared.b64(full.data, 2)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if lane == 0:
        T.ptx.mbarrier.arrive.shared.b64(full.data)
        T.ptx.mbarrier.arrive.shared.b64(full.data)
        T.ptx.mbarrier.arrive.shared.b64(ready.data)
    T.cuda.warp_sync()
    T.cuda.mbarrier_wait(ready.ptr_to([0]), 0)
    T.cuda.mbarrier_wait(full.ptr_to([0]), 0)
    output[lane] = 1
""",
        {"T": T},
    )
    inputs = {"output": np.zeros(32, dtype=np.int32)}
    assert synccheck(function, inputs).verdict == "clean"
    assert racecheck(function, inputs).verdict == "clean"


@pytest.mark.parametrize("start", ["128", "n * 32"])
def test_an_atomic_reaches_a_view_beside_one_of_its_size(start, tmp_path) -> None:
    function = _kernel(
        """
a[lane] = source[lane]
b[lane] = T.float32(0)
T.cuda.cta_sync()
T.cuda.atomic_add(b.ptr_to([lane % 4]), T.float32(1))
T.cuda.cta_sync()
output[lane] = a[lane]
output[32 + lane] = b[lane]
""",
        start,
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    counts = [8.0] * 4 + [0.0] * 28
    np.testing.assert_array_equal(result.outputs["output"][:32], _inputs()["source"][:32])
    np.testing.assert_array_equal(result.outputs["output"][32:], counts)
    assert racecheck(function, _inputs()).verdict == "clean"


@pytest.mark.parametrize("start", ["8192", "n * 2048"])
def test_a_matrix_descriptor_reaches_a_view_beside_one_of_its_size(start, tmp_path) -> None:
    # M=64, N=8, K=16. `decoy` has the size of the A operand and starts at byte 0.
    function = tvm_tirx.script.from_source(
        f"""@T.function
def kernel(n: T.int32, output: T.Tensor((64, 8), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128, dynamic_smem_bytes=17424))
    tid = T.cuda.thread_idx("x")
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn", align=1024)])
    decoy = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("bfloat16", "shared.dyn")),
        ty_args=[T.Tensor((4096,), "bfloat16", scope="shared.dyn")],
    )
    a = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {start}, ty=T.Ptr("bfloat16", "shared.dyn")),
        ty_args=[T.Tensor((4096,), "bfloat16", scope="shared.dyn")],
    )
    b = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 16384, ty=T.Ptr("bfloat16", "shared.dyn")),
        ty_args=[T.Tensor((512,), "bfloat16", scope="shared.dyn")],
    )
    barrier = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 17408, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint64", scope="shared.dyn")],
    )
    address = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 17416, ty=T.Ptr("uint32", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint32", scope="shared.dyn")],
    )
    word = T.alloc_local((1,), "float32")
    da: T.uint64
    db: T.uint64
    di: T.uint32
    for i in T.serial(32):
        decoy[tid + i * 128] = T.bfloat16(2)
        a[tid + i * 128] = T.bfloat16(1)
    for i in T.serial(4):
        b[tid + i * 128] = T.bfloat16(1)
    if warp == 0:
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(T.address_of(address[0]), 32)
        if lane == 0:
            T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()
    if warp == 0 and lane == 0:
        T.cuda.tcgen05.encode_instr_descriptor(
            T.address_of(di), d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16",
            M=64, N=8, K=16, trans_a=False, trans_b=False, n_cta_groups=1,
        )
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(da), T.address_of(a[0]), ldo=0, sdo=64, swizzle=3
        )
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(db), T.address_of(b[0]), ldo=0, sdo=64, swizzle=3
        )
        T.ptx["tcgen05.mma.cta_group::1.kind::f16"](
            address[0], da, db, di, 0, 0, 0, 0, T.ptx.pred(0)
        )
        T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
            T.address_of(barrier[0])
        )
    T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    for col in T.unroll(8):
        T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](word[0], address[0] + T.uint32(col))
        T.ptx.tcgen05.wait__ld.sync.aligned()
        if lane < 16:
            output[warp * 16 + lane, col] = word[0]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(address[0], 32)
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
""",
        {"T": T},
    )
    function = with_cuda_arch(function, "sm_100a")
    inputs = {"n": 4, "output": np.zeros((64, 8), dtype=np.float32)}
    result = Engine().run(transpile(function, cache_dir=tmp_path), inputs, outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], np.float32(16))
    for checker in (racecheck, synccheck):
        assert checker(function, inputs).verdict == "clean"


@pytest.mark.parametrize(("outer", "inner"), [("64", "64"), ("n * 16", "64"), ("64", "n * 16")])
def test_data_of_a_view_of_a_view_of_another_type(outer, inner, tmp_path) -> None:
    # `tail` holds uint16 and starts inside `a`; `c` holds float32 and is `b` under another name.
    function = _kernel(
        f"""
tail = T.decl_tensor(
    T.ptr_byte_offset(pool.data, {outer}, ty=T.Ptr("uint16", "shared.dyn")),
    ty_args=[T.Tensor((96,), "uint16", scope="shared.dyn")],
)
c = T.decl_tensor(
    T.ptr_byte_offset(tail.data, {inner}, ty=T.Ptr("float32", "shared.dyn")),
    ty_args=[T.Tensor((32,), "float32", scope="shared.dyn")],
)
{_st("a", "lane", "source[lane]")}
{_st("c", "31 - lane", "source[32 + lane]")}
T.cuda.cta_sync()
output[lane] = a[lane]
output[32 + lane] = b[31 - lane]
"""
    )
    result = Engine().run(transpile(function, cache_dir=tmp_path), _inputs(), outputs=("output",))
    np.testing.assert_array_equal(result.outputs["output"], _inputs()["source"])
    assert racecheck(function, _inputs()).verdict == "clean"
