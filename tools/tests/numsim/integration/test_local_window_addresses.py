"""ld.local/st.local through addresses inside the local window (cvta.to.local)."""

import numpy as np
import pytest

import tvm_tirx
from tests.numsim.support.execution import assert_rejected, run_checked
from tvm_tirx.script import tirx as T

TYPES = {"8": "uint32", "16": "uint16", "32": "uint32", "64": "uint64"}


def access_kernel(width, vector, by):
    """Store lane-dependent values with st.local and read them back with ld.local.

    ``by`` spells the address: the array's pointer, the pointer with a byte offset, or the
    author's own cvta.to.local with arithmetic on its result.
    """
    count = int(vector[1:]) if vector else 1
    dtype = TYPES[width]
    form = ".".join(filter(None, ("local_", vector, f"u{width}")))
    step = int(width) // 8 * count
    slot = step // np.dtype(dtype).itemsize if width != "8" else None
    address = {
        "pointer": f"array.ptr_to([{slot}])",
        "offset": f"T.ptx.addr(array.ptr_to([0]), {step})",
        "window": f"window[0] + T.uint64({step})",
    }[by]
    stored = ", ".join(f'T.cast(lane * 4 + {i} + 1, "{dtype}")' for i in range(count))
    loaded = ", ".join(f"value[{i}]" for i in range(count))
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((32, {count}), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    array = T.alloc_local((16,), "{dtype}")
    value = T.alloc_local((4,), "{dtype}")
    window = T.alloc_local((1,), "uint64")
    T.ptx.cvta.to.local_.u64(window[0], array.ptr_to([0]))
    T.ptx.st.{form}({address}, {stored})
    T.ptx.ld.{form}({loaded}, {address})
    for i in T.unroll({count}):
        output[lane, i] = T.cast(value[i], "uint32")
""",
        {"T": T},
    )


FORMS = [
    (width, vector, by)
    for width in TYPES
    for vector in ("", "v2", "v4")
    for by in ("pointer", "offset", "window")
    if not (width == "64" and vector == "v4") and not (width == "8" and by == "pointer")
]


@pytest.mark.parametrize("width,vector,by", FORMS)
def test_local_access_reads_what_it_stored(width, vector, by, tmp_path):
    count = int(vector[1:]) if vector else 1
    inputs = dict(output=np.zeros((32, count), np.uint32))
    result = run_checked(access_kernel(width, vector, by), inputs, cache_dir=tmp_path)
    expected = np.arange(32, dtype=np.uint32)[:, None] * 4 + np.arange(count, dtype=np.uint32) + 1
    np.testing.assert_array_equal(result.outputs["output"], expected)


@T.function
def two_arrays_and_plain_reads(output: T.Tensor((3, 32), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    first = T.alloc_local((8,), "uint32")
    second = T.alloc_local((8,), "uint32")
    window = T.alloc_local((1,), "uint64")
    for i in T.unroll(8):
        first[i] = 0
        second[i] = 0
    if lane % 2 == 0:
        T.ptx.cvta.to.local_.u64(window[0], first.ptr_to([lane % 8]))
    else:
        T.ptx.cvta.to.local_.u64(window[0], second.ptr_to([lane % 8]))
    T.ptx.st.local_.u32(window[0], T.cast(lane + 1, "uint32"))
    T.ptx.st.local_.u32(window[0], T.uint32(99), pred=lane >= 16)
    output[0, lane] = first[lane % 8]
    output[1, lane] = second[lane % 8]
    T.ptx.ld.local_.u32(output[2, lane], window[0])


def test_window_addresses_name_each_lanes_array(tmp_path):
    result = run_checked(
        two_arrays_and_plain_reads, dict(output=np.zeros((3, 32), np.uint32)), cache_dir=tmp_path
    )
    lane = np.arange(32, dtype=np.uint32)
    value = np.where(lane >= 16, 99, lane + 1)
    even = lane % 2 == 0
    np.testing.assert_array_equal(
        result.outputs["output"], [np.where(even, value, 0), np.where(even, 0, value), value]
    )


def outcome_kernel(access):
    return tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    first = T.alloc_local((8,), "uint32")
    second = T.alloc_local((64,), "uint32")
    window = T.alloc_local((1,), "uint64")
    first[0] = 0
    for i in T.unroll(64):
        second[i] = 0
    T.ptx.cvta.to.local_.u64(window[0], first.ptr_to([0]))
    {access}
    output[lane] = first[0] + second[0]
""",
        {"T": T},
    )


# The second array starts 32 elements after the first one in the simulated window.
@pytest.mark.parametrize(
    "access",
    [
        "T.ptx.st.local_.u32(first.ptr_to([lane // 31 * 8]), T.uint32(1))",
        "T.ptx.st.local_.u32(first.ptr_to([32]), T.uint32(1))",
        "T.ptx.st.local_.u32(first.ptr_to([48]), T.uint32(1))",
        "T.ptx.ld.local_.u32(second[0], first.ptr_to([48]))",
        "T.ptx.st.local_.v2.u32(first.ptr_to([48]), T.uint32(1), T.uint32(1))",
        "T.ptx.st.local_.u32(T.ptx.addr(first.ptr_to([0]), 192), T.uint32(1))",
        "T.ptx.st.local_.u32(T.ptx.addr(first.ptr_to([0]), -4), T.uint32(1))",
        "T.ptx.st.local_.u32(window[0] + T.uint64(1 << 20), T.uint32(1))",
    ],
)
def test_an_access_past_the_array_is_out_of_bounds(access, tmp_path):
    inputs = dict(output=np.zeros(32, np.uint32))
    assert_rejected(outcome_kernel(access), inputs, "out-of-bounds", cache_dir=tmp_path)


@pytest.mark.parametrize(
    "pointer",
    [
        'T.reinterpret(first.ptr_to([0]), ty="handle")',
        'T.ptx.addr(T.reinterpret(first.ptr_to([0]), ty="handle"), 4)',
    ],
)
def test_a_pointer_that_nothing_converts_is_reported(pointer, tmp_path):
    kernel = outcome_kernel(f"T.ptx.st.local_.u32({pointer}, T.uint32(1))")
    inputs = dict(output=np.zeros(32, np.uint32))
    assert_rejected(kernel, inputs, "its operand is a generic pointer", cache_dir=tmp_path)


def test_an_address_converted_twice_is_reported(tmp_path):
    twice = 'T.ptr_byte_offset(T.reinterpret(window[0], ty="handle"), 8, ty=T.Ptr("uint32"))'
    kernel = outcome_kernel(f"T.ptx.st.local_.u32({twice}, T.uint32(1))")
    inputs = dict(output=np.zeros(32, np.uint32))
    assert_rejected(kernel, inputs, "already an address inside a window", cache_dir=tmp_path)


@pytest.mark.parametrize(
    "address,element",
    [
        ('T.reinterpret(window[0], ty="handle")', 0),
        ('T.ptx.addr(T.reinterpret(window[0], ty="handle"), 8)', 2),
        ("handle", 0),
        ("T.ptx.addr(handle, 8)", 2),
        ("pointer", 3),
        ("T.ptx.addr(pointer, 8)", 5),
    ],
)
def test_variables_hold_window_addresses_and_pointers(address, element, tmp_path):
    kernel = tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    array = T.alloc_local((8,), "uint32")
    window = T.alloc_local((1,), "uint64")
    T.ptx.cvta.to.local_.u64(window[0], array.ptr_to([0]))
    handle: T.let[T.handle] = T.reinterpret(window[0], ty="handle")
    pointer = array.ptr_to([3])
    T.ptx.st.local_.u32({address}, T.cast(lane + 1, "uint32"))
    output[lane] = array[{element}]
""",
        {"T": T},
    )
    result = run_checked(kernel, dict(output=np.zeros(32, np.uint32)), cache_dir=tmp_path)
    np.testing.assert_array_equal(result.outputs["output"], np.arange(1, 33))


@T.function
def global_pointer(source: T.Tensor((32,), "uint32"), output: T.Tensor((32,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    T.ptx.ld.local_.u32(output[lane], source.ptr_to([lane]))


def test_a_pointer_to_other_memory_has_no_local_address(tmp_path):
    inputs = dict(source=np.arange(32, dtype=np.uint32), output=np.zeros(32, np.uint32))
    assert_rejected(
        global_pointer,
        inputs,
        "requires a generic address of the thread's local memory",
        cache_dir=tmp_path,
    )
