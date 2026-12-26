"""What nothing has written reads as a fixed non-zero value in memory, and as zero in registers."""

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tvm_tirx.script import tirx as T

WORD = 0x41414141

HEAD = """
@T.function
def kernel(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
"""
ALLOC = """
    address = T.alloc_shared((1,), "uint32")
    word = T.alloc_local((1,), "uint32")
    T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(T.address_of(address[0]), 32)
    T.cuda.warp_sync()
"""
FREE = """
    T.ptx.tcgen05.wait__ld.sync.aligned()
    output[lane] = word[0]
    T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(address[0], 32)
    T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
"""


def kernel(body, head=HEAD):
    return tvm_tirx.script.from_source(head + body, {"T": T})


def run(func, tmp_path, inputs=None):
    inputs = inputs or {"output": np.zeros(32, np.uint32)}
    return numsim.Engine().run(numsim.transpile(func, cache_dir=tmp_path), inputs)


def assert_reviewed(func, inputs=None):
    """Both checkers report the read, as an observation only."""
    for checker in (synccheck, racecheck):
        report = checker(func, inputs or {"output": np.zeros(32, np.uint32)})
        assert report.verdict == "review", report.format()
        assert {finding.kind for finding in report.findings} == {"uninitialized_read"}


@pytest.mark.parametrize(
    ("space", "used", "body"),
    [
        ("shared", WORD, 'm = T.alloc_shared((32,), "uint32")\n    output[lane] = m[lane]'),
        # A load hands the bytes of tensor memory on, and the read of the register is reported.
        (
            "register",
            WORD,
            ALLOC
            + "    word[0] = 7\n"
            + '    T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](word[0], address[0])'
            + FREE,
        ),
        ("register", 0, 'm = T.alloc_local((4,), "uint32")\n    output[lane] = m[1]'),
        ("register", 0, 'm = T.alloc_local((4,), "uint32")\n    output[lane] = m[lane % 4]'),
        ("register", 0, "m: T.uint32\n    T.ptx.st.global_.u32(output.ptr_to([lane]), m)"),
        ("register", 0, 'm = T.local_scalar("uint32")\n    output[lane] = m'),
    ],
    ids=["shared", "tmem", "array", "indexed-array", "variable", "scalar"],
)
def test_memory_is_filled_and_registers_are_not(space, used, body, tmp_path):
    func = kernel("    " + body.lstrip("\n "))
    result = run(func, tmp_path)
    np.testing.assert_array_equal(result.outputs["output"], np.full(32, used, np.uint32))
    assert {item["kind"] for item in result.diagnostics} == {"uninitialized_read"}
    assert {item["space"] for item in result.diagnostics} == {space}
    text = "the simulator used 0x41 for each such byte" if used else "the simulator used 0"
    assert all(item["message"].endswith(text) for item in result.diagnostics)
    assert_reviewed(func)


@pytest.mark.parametrize("space", ["shared", "local"])
def test_a_partly_written_word_keeps_its_written_bytes(space, tmp_path):
    func = kernel(f"""
    raw = T.alloc_{space}((128,), "uint8")
    raw[{"lane * 4 + " if space == "shared" else ""}1] = T.cast(lane, "uint8")
    T.cuda.cta_sync()
    words = T.decl_tensor(raw.data, ty_args=[T.Tensor((32,), "uint32", scope="{space}")])
    output[lane] = words[{"lane" if space == "shared" else 0}]
""")
    result = run(func, tmp_path)
    unwritten = 0x41410041 if space == "shared" else 0
    expected = unwritten | np.arange(32, dtype=np.uint32) << 8
    np.testing.assert_array_equal(result.outputs["output"], expected)


def test_global_memory_keeps_the_values_of_the_caller(tmp_path):
    func = kernel("    T.ptx.ld.global_.u32(output[lane], output.ptr_to([lane]))")
    given = np.arange(32, dtype=np.uint32)
    result = run(func, tmp_path, {"output": given.copy()})
    np.testing.assert_array_equal(result.outputs["output"], given)
    assert result.diagnostics == []


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_floats_are_about_twelve(dtype, tmp_path):
    func = kernel(f"""
    m = T.alloc_shared((32,), "{dtype}")
    output[lane] = T.reinterpret(T.cast(m[lane], "float32"), ty="uint32")
""")
    values = run(func, tmp_path).outputs["output"].view(np.float32)
    assert np.all((values > 12) & (values < 12.1))


@pytest.mark.parametrize(("space", "value"), [("shared", 1), ("local", 2)])
def test_a_never_set_predicate_is_false_in_a_register_only(space, value, tmp_path):
    func = kernel(f"""
    chosen = T.alloc_{space}((1,), "bool")
    if chosen[0]:
        output[lane] = 1
    else:
        output[lane] = 2
""")
    result = run(func, tmp_path)
    np.testing.assert_array_equal(result.outputs["output"], np.full(32, value, np.uint32))
    assert {item["kind"] for item in result.diagnostics} == {"uninitialized_read"}


def test_a_product_added_onto_an_unset_register_is_right(tmp_path):
    """The compiler takes zero for this accumulator, and such a kernel is correct."""
    func = kernel("""
    a = T.alloc_local((4,), "uint32")
    b = T.alloc_local((2,), "uint32")
    total = T.alloc_local((4,), "float32")
    for i in T.unroll(4):
        a[i] = 0
    for i in T.unroll(2):
        b[i] = 0
    T.ptx.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32(
        total[0], total[1], total[2], total[3], a[0], a[1], a[2], a[3], b[0], b[1],
        total[0], total[1], total[2], total[3])
    output[lane] = T.reinterpret(total[0], ty="uint32")
""")
    result = run(func, tmp_path, {"output": np.ones(32, np.uint32)})
    np.testing.assert_array_equal(result.outputs["output"], np.zeros(32, np.uint32))
    assert {item["space"] for item in result.diagnostics} == {"register"}


ACCUMULATE = """
@T.function
def kernel(accumulate: T.int32, output: T.Tensor((128, 8), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    a = T.alloc_shared((8192,), "uint8")
    b = T.alloc_shared((1024,), "uint8")
    address = T.alloc_shared((1,), "uint32")
    word = T.alloc_local((1,), "uint32")
    desc_i: T.uint32
    desc_a: T.uint64
    desc_b: T.uint64
    if warp == 0:
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(T.address_of(address[0]), 32)
        for i in T.serial(256):
            a[lane + i * 32] = 0
        for i in T.serial(32):
            b[lane + i * 32] = 0
    T.cuda.cta_sync()
    if warp == 0 and lane == 0:
        T.cuda.tcgen05.encode_instr_descriptor(
            T.address_of(desc_i),
            d_dtype="float32", a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn",
            M=64, N=8, K=32, trans_a=False, trans_b=False, n_cta_groups=1)
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(desc_a), T.address_of(a[0]), ldo=0, sdo=64, swizzle=3)
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(desc_b), T.address_of(b[0]), ldo=0, sdo=64, swizzle=3)
        T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4"](
            T.uint32(0), desc_a, desc_b, desc_i, T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0),
            T.ptx.pred(T.cast(accumulate, "uint32")))
    T.cuda.cta_sync()
    for col in T.unroll(8):
        T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](word[0], address[0] + T.uint32(col))
        T.ptx.tcgen05.wait__ld.sync.aligned()
        if lane < 16:
            output[warp * 32 + lane, col] = T.reinterpret(word[0], ty="float32")
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(address[0], 32)
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
"""


def test_a_product_added_onto_unwritten_tensor_memory_is_wrong(tmp_path):
    """0 x 0 added onto accumulators nothing wrote: zero would hide the missing reset."""
    func = kernel("", ACCUMULATE)
    module = numsim.transpile(func, cache_dir=tmp_path)
    rows = np.arange(128) % 32 < 16
    for accumulate, expected in ((0, 0.0), (1, np.array(WORD, np.uint32).view(np.float32))):
        result = numsim.Engine().run(
            module, {"accumulate": accumulate, "output": np.zeros((128, 8), np.float32)}
        )
        np.testing.assert_array_equal(result.outputs["output"][rows], expected)
        spaces = {item["space"] for item in result.diagnostics}
        assert ("tmem" in spaces) == bool(accumulate)


# A kernel that is steered by a never-written value stops with an error that
# says where, and the read stands beside it.
@pytest.mark.parametrize(
    ("body", "kinds"),
    [
        ('i = T.alloc_shared((1,), "int32")\n    output[i[0]] = 1', {"oob"}),
        ('i = T.alloc_shared((1,), "int64")\n    output[i[0]] = 1', {"oob"}),
        ('i = T.alloc_shared((1,), "int32")\n    m = T.alloc_shared((32,), "uint32")\n'
         "    m[i[0]] = 1", {"oob"}),
        ('p = T.alloc_shared((1,), "uint64")\n'
         '    T.ptx.ld.global_.u32(output[lane], T.reinterpret(p[0], ty="handle"))', {"oob"}),
        ('n = T.alloc_shared((1,), "int32")\n    x = T.alloc_local((1,), "uint32")\n    x[0] = 0\n'
         "    for i in T.serial(n[0]):\n        x[0] = x[0] + 1\n    output[lane] = x[0]",
         {"analysis_incomplete"}),
        ('go = T.alloc_shared((1,), "bool")\n    x = T.alloc_local((1,), "uint32")\n    x[0] = 0\n'
         "    while go[0]:\n        x[0] = x[0] + 1\n    output[lane] = x[0]",
         {"analysis_incomplete"}),
        ('p = T.alloc_shared((1,), "uint32")\n'
         "    T.ptx.ld.shared.u32(output[lane], p[0])", None),
        (ALLOC + '    a = T.alloc_shared((1,), "uint32")\n'
         '    T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](word[0], a[0])' + FREE, None),
    ],
    ids=[
        "index32", "index64", "shared-index", "pointer",
        "loop-bound", "loop-condition", "shared-pointer", "tmem",
    ],
)
def test_control_by_an_unwritten_value_ends_with_an_error(body, kinds, tmp_path):
    func = kernel("    " + body.lstrip("\n "))
    for checker in (synccheck, racecheck):
        report = checker(func, {"output": np.zeros(32, np.uint32)})
        assert report.verdict in ("error", "incomplete"), report.format()
        found = {finding.kind for finding in report.findings}
        assert "uninitialized_read" in found, report.format()
        assert found - {"uninitialized_read"}, report.format()
        if kinds:
            assert kinds <= found, report.format()
        if "analysis_incomplete" in found:  # a loop without an end stops at the limit of its rounds
            assert "native_loop_iterations" in str(
                [finding.details.get("resource") for finding in report.findings]
            ), report.format()
    with pytest.raises(numsim.NumSimExecutionError):
        run(func, tmp_path)
