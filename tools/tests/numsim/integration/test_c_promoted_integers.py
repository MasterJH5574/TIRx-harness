"""8- and 16-bit integer expressions whose value is fixed by C's integer promotion.

TIRx gives ``x << 16`` the dtype of ``x``, but CUDA code generation prints the bare
C operator, and C computes the operators of 8- and 16-bit operands in ``int``. The
result is reduced to the narrow dtype only where the generated code converts it: a
typed variable, a typed argument, a store, or a cast to another narrow dtype.
"""

import operator

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tvm_tirx.script import tirx as T

DTYPES = ("uint8", "int8", "uint16", "int16")


class _Kernel:
    """The operations that a case spells differently in TIRx and in the C model."""

    minimum, maximum = staticmethod(txl.min), staticmethod(txl.max)
    trunc_div = staticmethod(lambda a, b: tvm_tirx.tirx.truncdiv(a, b))
    trunc_mod = staticmethod(lambda a, b: tvm_tirx.tirx.truncmod(a, b))
    select = staticmethod(lambda c, a, b: T.Select(c, a, b))
    choose = staticmethod(lambda dtype, c, a, b: txl.if_then_else(c, a, b))
    to = staticmethod(lambda value, dtype: txl.cast(value, dtype))


class _C:
    """The same operations on C ints, held in int64 arrays."""

    minimum, maximum = np.minimum, np.maximum
    trunc_div = staticmethod(lambda a, b: np.trunc(a / b).astype(np.int64))
    trunc_mod = staticmethod(lambda a, b: np.fmod(a, b))
    select = np.where
    # code generation assigns each branch to a variable of the result dtype
    choose = staticmethod(lambda dtype, c, a, b: np.where(c, _C.to(a, dtype), _C.to(b, dtype)))
    to = staticmethod(lambda value, dtype: value.astype(dtype).astype(np.int64))


# name: expression of x and y, of dtype d, with the operations m
EXPRESSIONS = {
    "shift_left": lambda m, x, y, d: x << (np.dtype(d).itemsize * 8),
    "shift_left_by_value": lambda m, x, y, d: x << (y & 15),
    "shift_right_by_value": lambda m, x, y, d: x >> (y & 15),
    "shift_left_then_right": lambda m, x, y, d: (x << 7) >> 5,
    "add": lambda m, x, y, d: x + y,
    "subtract": lambda m, x, y, d: x - y,
    "multiply": lambda m, x, y, d: x * y,
    "negate": lambda m, x, y, d: -x if d[0] == "i" else 0 - x,
    "complement": lambda m, x, y, d: ~x,
    "and_of_sum": lambda m, x, y, d: (x + y) & (x * y),
    "or_of_sum": lambda m, x, y, d: (x + y) | y,
    "xor_of_sum": lambda m, x, y, d: (x + y) ^ x,
    "plain_bitwise": lambda m, x, y, d: (x & y) ^ (x | y),
    "minimum_of_sum": lambda m, x, y, d: m.minimum(x + y, y),
    "maximum_of_sum": lambda m, x, y, d: m.maximum(x + y, y),
    "select": lambda m, x, y, d: m.select(x < y, x + y, y),
    "if_then_else": lambda m, x, y, d: m.choose(d, x < y, x + y, y),
    "truncating_division": lambda m, x, y, d: m.trunc_div(x - y, y | 1),
    "truncating_remainder": lambda m, x, y, d: m.trunc_mod(x - y, y | 1),
    "cast_to_own_dtype": lambda m, x, y, d: m.to(x + y, d) if m is _Kernel else x + y,
    "cast_to_narrower": lambda m, x, y, d: m.to(x + y, "uint8" if d != "uint8" else "int8"),
}
COMPARISONS = {
    "less": operator.lt,
    "less_equal": operator.le,
    "greater": operator.gt,
    "greater_equal": operator.ge,
    "equal": operator.eq,
    "not_equal": operator.ne,
}


def _operands(dtype):
    limits = np.iinfo(dtype)
    edges = np.array([limits.min, limits.min + 1, limits.max - 1, limits.max, 0, 1], dtype)
    rng = np.random.default_rng(7)
    values = rng.integers(limits.min, limits.max, (2, 256), dtype, endpoint=True)
    values[0, :36], values[1, :36] = np.repeat(edges, 6), np.tile(edges, 6)
    return values


@pytest.mark.parametrize("dtype", DTYPES)
def test_expressions_match_c(tmp_path, dtype):
    a, b = _operands(dtype)
    names = [*EXPRESSIONS, *COMPARISONS]
    columns = len(names) + 4

    @txl.kernel(check_ir=False)
    def kernel(
        A: txl.Tensor((256,), dtype),
        B: txl.Tensor((256,), dtype),
        out: txl.Tensor((256, columns), "int32"),
        real: txl.Tensor((256,), "float32"),
        stored: txl.Tensor((256,), dtype),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=2, block=128))
        t = txl.cta_id() * 128 + txl.thread_id()
        x, y, bound = (txl.local_scalar(dtype) for _ in range(3))
        txl.assign(x, A[t])
        txl.assign(y, B[t])
        for column, expression in enumerate(EXPRESSIONS.values()):
            txl.assign(out[t, column], txl.int32(expression(_Kernel, x, y, dtype)))
        for column, compare in enumerate(COMPARISONS.values(), len(EXPRESSIONS)):
            txl.assign(out[t, column], txl.int32(compare(x + y, y)))
        # A narrow variable, a narrow store and a float cast each convert the int.
        txl.assign(bound, x + y)
        txl.assign(out[t, len(names)], txl.int32(bound))
        txl.assign(stored[t], x << 3)
        txl.assign(real[t], txl.float32(x * y))
        # One int64 result keeps the sign of the int.
        wide = txl.local_scalar("int64")
        txl.assign(wide, txl.int64(x - y))
        txl.assign(out[t, len(names) + 1], txl.int32(wide >> 32))
        # One operand is uniform across the warp.
        lead = txl.local_scalar(dtype)
        txl.assign(lead, A[0])
        txl.assign(out[t, len(names) + 2], txl.int32(txl.cast(255 if dtype[0] == "u" else 127, dtype) + lead))
        txl.assign(out[t, len(names) + 3], txl.int32((y + x) * (x - y)))

    x, y = a.astype(np.int64), b.astype(np.int64)
    top = 255 if dtype[0] == "u" else 127
    expected = [expression(_C, x, y, dtype) for expression in EXPRESSIONS.values()]
    expected += [compare(x + y, y) for compare in COMPARISONS.values()]
    expected += [_C.to(x + y, dtype), (x - y) >> 32, top + x[0] + 0 * x, (x + y) * (x - y)]
    inputs = {
        "A": a,
        "B": b,
        "out": np.zeros((256, columns), np.int32),
        "real": np.zeros(256, np.float32),
        "stored": np.zeros(256, dtype),
    }
    module = numsim.transpile(kernel.func, cache_dir=tmp_path)
    outputs = numsim.Engine().run(module, inputs, outputs=("out", "real", "stored")).outputs
    names += ["bound", "sign", "uniform", "product"]
    for column, (name, value) in enumerate(zip(names, expected, strict=True)):
        value = np.asarray(value).astype(np.int64).astype(np.int32)
        np.testing.assert_array_equal(outputs["out"][:, column], value, err_msg=name)
    np.testing.assert_array_equal(
        outputs["real"], (x * y).astype(np.int32).astype(np.float32), err_msg="real"
    )
    np.testing.assert_array_equal(outputs["stored"], _C.to(x << 3, dtype), err_msg="stored")


@txl.kernel(check_ir=False)
def bf16_bits(source: txl.Tensor((32,), "bfloat16"), out: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    lane = txl.lane_id()
    bits, word = txl.local_scalar("uint16"), txl.local_scalar("uint32")
    txl.ptx.ld.global_.u16(bits, source.ptr_to([lane]))
    txl.assign(word, bits << 16)
    value = txl.local_scalar("float32")
    txl.assign(value, txl.reinterpret(word, ty=txl.float32))
    txl.ptx.st.global_.f32(out.ptr_to([lane]), value)


def test_shifted_bf16_bits_are_the_float(tmp_path):
    values = np.arange(-16, 16, dtype=np.float32)
    inputs = {
        "source": (values.view(np.uint32) >> 16).astype(np.uint16),
        "out": np.zeros(32, np.float32),
    }
    module = numsim.transpile(bf16_bits.func, cache_dir=tmp_path)
    output = numsim.Engine().run(module, inputs, outputs=("out",)).outputs["out"]
    np.testing.assert_array_equal(output, values)


@txl.kernel(check_ir=False)
def wide_index(
    source: txl.Tensor((32,), "uint16"),
    out: txl.Tensor((80032,), "int32"),
    table: txl.Tensor((2, 80032), "int32"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    t = txl.thread_id()
    x = txl.local_scalar("uint16")
    txl.assign(x, source[t])
    txl.assign(out[x + x], t + 1)
    txl.assign(table[1, x + x], out[x + x] + 1)
    txl.ptx.st.global_.b32(table.ptr_to([0, x << 1]), txl.uint32(t + 3))


def test_a_tensor_index_is_an_int(tmp_path):
    """`x + x` of 40000 is element 80000, not 14464."""
    source = np.arange(39984, 40016, dtype=np.uint16)
    lane = np.arange(32)
    out, table = np.zeros(80032, np.int32), np.zeros((2, 80032), np.int32)
    inputs = {"source": source, "out": out, "table": table}
    module = numsim.transpile(wide_index.func, cache_dir=tmp_path)
    got = numsim.Engine().run(module, inputs, outputs=("out", "table")).outputs
    element = 2 * source.astype(np.int64)
    out[element] = lane + 1
    table[1, element] = lane + 2
    table[0, element] = lane + 3
    np.testing.assert_array_equal(got["out"], out)
    np.testing.assert_array_equal(got["table"], table)


def _two_writers(path, other):
    @txl.kernel(check_ir=False)
    def kernel(base: txl.Tensor((64,), "uint16"), out: txl.Tensor((66000,), "uint32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64))
        t = txl.thread_id()
        x = txl.local_scalar("uint16")
        txl.assign(x, base[t])
        with txl.if_(t == 0), txl.then_():
            if path == "index":
                txl.assign(out[(x << 8) >> 8], 1)
            elif path == "wide_index":
                txl.assign(out[x + x], 1)
            else:
                txl.ptx.st.global_.b32(txl.ptx.addr(out.ptr_to([0]), x << 4), txl.uint32(1))
        with txl.if_(t == 32), txl.then_():
            txl.assign(out[other], 2)

    return kernel.func


@pytest.mark.parametrize(
    ("path", "value", "written", "reduced"),
    # The element written in C, and the one the same expression names in uint16.
    [
        ("index", 257, 257, 1),
        ("wide_index", 32900, 65800, 264),
        ("byte_offset", 0x1000, 0x4000, 0),
    ],
)
def test_racecheck_uses_the_promoted_address(path, value, written, reduced):
    def verdict(other):
        inputs = {"base": np.full(64, value, np.uint16), "out": np.zeros(66000, np.uint32)}
        return racecheck(_two_writers(path, other), inputs).verdict

    assert verdict(reduced) == "clean"
    assert verdict(written) == "error"


@txl.kernel(check_ir=False)
def branch_on_sum(source: txl.Tensor((64,), "uint16"), out: txl.Tensor((64,), "uint32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64))
    t = txl.thread_id()
    x = txl.local_scalar("uint16")
    txl.assign(x, source[t])
    # Never true in C; in uint16 the sum of warp 1 would wrap and skip its barrier.
    with txl.if_(x + x < x):
        with txl.then_():
            txl.assign(out[t], 1)
        with txl.else_():
            txl.cuda.cta_sync()
            txl.assign(out[t], 2)


def test_checkers_take_the_promoted_branch():
    source = np.repeat(np.array([1, 0x9000], np.uint16), 32)
    for check in (synccheck, racecheck):
        report = check(branch_on_sum.func, {"source": source, "out": np.zeros(64, np.uint32)})
        assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    ("predicate", "satisfied"),
    [
        ("T.Cast('uint32', T.Cast('uint16', current) << T.uint16(8)) == T.uint32(0x123400)", 0x1234),
        ("T.Cast('uint16', current) + T.uint16(1) > T.uint16(0xFFFF)", 0xFFFF),
        ("T.Cast('uint32', ~T.Cast('uint8', current)) == T.uint32(0xFFFFFF00)", 0xFF),
        ("T.Select(T.Cast('uint8', current) * T.uint8(2) > T.uint8(255), T.uint8(1), T.uint8(0))"
         " == T.uint8(1)", 0x80),
    ],
)
def test_wait_predicate_is_promoted(tmp_path, predicate, satisfied):
    kernel = tvm_tirx.script.from_source(
        f"""
@T.function
def wait(state: T.Tensor((32,), "uint32"), out: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.linear_thread_id()
    seen = T.alloc_local((1,), "uint32")
    seen[0] = 0
    T.cuda.wait_until(seen[0], state.ptr_to([lane]), lambda current: {predicate})
    out[lane] = seen[0]
""",
        {"T": T},
    )
    inputs = {"state": np.full(32, satisfied, np.uint32), "out": np.zeros(32, np.uint32)}
    module = numsim.transpile(kernel, cache_dir=tmp_path)
    output = numsim.Engine().run(module, inputs, outputs=("out",)).outputs["out"]
    np.testing.assert_array_equal(output, inputs["state"])
