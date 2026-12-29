"""Observable NumSim behavior for canonical host-created TensorMaps."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tirx_harness.numsim.errors import InvalidLaunchError, UnsupportedTIRxError
from tvm_tirx.script import tirx as T


def _typed_host_tensor_map_store(elements):
    @T.function
    def typed_store(output: T.Tensor((32,), "int32")):
        tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
        T.cuda.tensormap_encode_tiled(
            tensor_map,
            output.data,
            elements,
            32,
            1,
            descriptor_dtype="int32",
            rank=1,
            interleave=0,
            swizzle=0,
            l2_promotion=2,
            oob_fill=0,
            force_cu_dtype=-1,
        )
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        shared = T.alloc_shared((32,), "int32")
        shared[lane] = lane
        T.cuda.warp_sync()
        T.ptx.fence.proxy.async_.shared__cta()
        if lane == 0:
            T.evaluate(
                T.ptx["cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group"](
                    T.address_of(tensor_map), 0, T.address_of(shared[0])
                )
            )
            T.ptx.cp.async_.bulk.commit_group()
            T.ptx.cp.async_.bulk.wait_group.read(0)

    return typed_store


typed_host_encoded_tensor_map_store = _typed_host_tensor_map_store(32)


def _typed_host_tensor_map_2d(swizzle=3):
    @T.function
    def kernel(source: T.Tensor((64, 64), "bfloat16"), output: T.Tensor((32,), "int32")):
        tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
        T.cuda.tensormap_encode_tiled(
            tensor_map,
            source.data,
            64,
            64,
            128,
            64,
            64,
            1,
            1,
            descriptor_dtype="bfloat16",
            rank=2,
            interleave=0,
            swizzle=swizzle,
            l2_promotion=2,
            oob_fill=0,
            force_cu_dtype=-1,
        )
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        output[lane] = 0

    return kernel


def test_typed_tensor_map_store_executes_its_descriptor(tmp_path):
    module = numsim.transpile(typed_host_encoded_tensor_map_store, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"output": np.zeros(32, dtype=np.int32)})
    np.testing.assert_array_equal(result.outputs["output"], np.arange(32, dtype=np.int32))


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_typed_tensor_maps_are_accepted_by_native_checkers(checker):
    checker(
        typed_host_encoded_tensor_map_store, {"output": np.zeros(32, dtype=np.int32)}
    ).require_clean()
    checker(
        _typed_host_tensor_map_2d(),
        {
            "source": np.zeros((64, 64), dtype=np.uint16),
            "output": np.zeros(32, dtype=np.int32),
        },
    ).require_clean()


def test_typed_tensor_map_modes_are_validated(tmp_path):
    with pytest.raises(UnsupportedTIRxError, match="swizzle enum value 99"):
        numsim.transpile(_typed_host_tensor_map_2d(swizzle=99), cache_dir=tmp_path)


def test_an_error_in_a_tensor_map_names_the_map_and_the_line_that_declares_it(tmp_path):
    module = numsim.transpile(_typed_host_tensor_map_store(64), cache_dir=tmp_path)
    with pytest.raises(numsim.NumSimExecutionError, match="requires 256 global bytes") as error:
        numsim.Engine().run(module, {"output": np.zeros(32, dtype=np.int32)})
    details = error.value.finding["details"]
    assert details["subject"]["operand"] == "tensor_map"
    lines, first = inspect.getsourcelines(_typed_host_tensor_map_store)
    declared = first + next(i for i, line in enumerate(lines) if "tensormap_encode_tiled" in line)
    assert details["operation"]["source"]["source_span"]["line"] == declared


def _offset_tensor_map(address, elements=32):
    """Store 0..31 through a TensorMap that starts at ``address(output, n)``."""

    @T.function
    def kernel(output: T.Tensor((4, 32), "int32"), n: T.int32):
        tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
        T.cuda.tensormap_encode_tiled(
            tensor_map,
            address(output, n),
            elements,
            32,
            1,
            descriptor_dtype="int32",
            rank=1,
            interleave=0,
            swizzle=0,
            l2_promotion=2,
            oob_fill=0,
            force_cu_dtype=-1,
        )
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        shared = T.alloc_shared((32,), "int32")
        shared[lane] = lane
        T.cuda.warp_sync()
        T.ptx.fence.proxy.async_.shared__cta()
        if lane == 0:
            T.evaluate(
                T.ptx["cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group"](
                    T.address_of(tensor_map), 0, T.address_of(shared[0])
                )
            )
            T.ptx.cp.async_.bulk.commit_group()
            T.ptx.cp.async_.bulk.wait_group.read(0)

    return kernel


_INT32 = T.Ptr("int32")


def _bytes(pointer, offset):
    return T.ptr_byte_offset(pointer, offset, ty=_INT32)


_OFFSET_INPUTS = {"output": np.zeros((4, 32), dtype=np.int32), "n": 2}
_ADDRESSES = {
    "handle offset": lambda output, n: T.handle_add_byte_offset(output.data, 256),
    "pointer offset": lambda output, n: _bytes(output.data, 256),
    "int64 offset": lambda output, n: _bytes(output.data, T.int64(256)),
    "tensor": lambda output, n: _bytes(output, 256),
    "nested": lambda output, n: _bytes(_bytes(output.data, 384), -128),
    "cast": lambda output, n: _bytes(T.reinterpret(output.data, ty=T.Ptr("uint8")), 256),
    "of an element": lambda output, n: _bytes(output.ptr_to([1, 0]), 128),
    "runtime offset": lambda output, n: _bytes(output.data, n * 128),
    "runtime element": lambda output, n: output.ptr_to([n, 0]),
}


@pytest.mark.parametrize("address", _ADDRESSES.values(), ids=_ADDRESSES)
def test_a_tensor_map_starts_where_its_pointer_points(address, tmp_path):
    kernel = _offset_tensor_map(address)
    result = numsim.Engine().run(numsim.transpile(kernel, cache_dir=tmp_path), _OFFSET_INPUTS)
    expected = np.zeros((4, 32), dtype=np.int32)
    expected[2] = np.arange(32)
    np.testing.assert_array_equal(result.outputs["output"], expected)
    for checker in (synccheck, racecheck):
        checker(kernel, _OFFSET_INPUTS).require_clean()


@pytest.mark.parametrize("offset", [260, 264, 400, 512, 516, -16])
def test_a_wrong_tensor_map_address_is_found_in_every_spelling(offset, tmp_path):
    messages = set()
    for address in (
        lambda output, n: T.handle_add_byte_offset(output.data, offset),
        lambda output, n: _bytes(output.data, offset),
        lambda output, n: _bytes(output, offset),
        lambda output, n: _bytes(output.data, n * (offset // 2)),
    ):
        module = numsim.transpile(_offset_tensor_map(address), cache_dir=tmp_path)
        with pytest.raises((numsim.NumSimError, ValueError)) as error:
            numsim.Engine().run(module, _OFFSET_INPUTS)
        messages.add(str(error.value).split(" at ")[0])
    assert len(messages) == 1, messages


# Host lines before the encode call, and the address it takes: byte 256 of `output`.
_DECLARED_ADDRESSES = {
    "bound pointer": (
        "p: T.let[T.Ptr(T.int32)] = T.ptr_byte_offset(output, 256, ty=INT32)",
        "p",
    ),
    "offset of a bound pointer": (
        "p: T.let[T.Ptr(T.int32)] = output.data",
        "T.ptr_byte_offset(p, 256, ty=INT32)",
    ),
    "view of a tensor": (
        "w = T.decl_tensor(output, ty_args=[T.Tensor((128,), 'int32')])",
        "w.ptr_to([64])",
    ),
    "view of an offset": (
        "w = T.decl_tensor(T.ptr_byte_offset(output, 128, ty=INT32), "
        "ty_args=[T.Tensor((96,), 'int32')])",
        "T.ptr_byte_offset(w, 128, ty=INT32)",
    ),
}


@pytest.mark.parametrize(
    ("line", "address"), _DECLARED_ADDRESSES.values(), ids=_DECLARED_ADDRESSES
)
def test_a_tensor_map_follows_a_declared_pointer(line, address, tmp_path):
    kernel = tvm_tirx.script.from_source(
        f"""@T.function
def kernel(output: T.Tensor((4, 32), "int32")):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    {line}
    T.cuda.tensormap_encode_tiled(
        tensor_map, {address}, 32, 32, 1, descriptor_dtype="int32", rank=1, interleave=0,
        swizzle=0, l2_promotion=2, oob_fill=0, force_cu_dtype=-1)
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((32,), "int32")
    shared[lane] = lane
    T.cuda.warp_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    if lane == 0:
        T.evaluate(T.ptx["cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group"](
            T.address_of(tensor_map), 0, T.address_of(shared[0])))
        T.ptx.cp.async_.bulk.commit_group()
        T.ptx.cp.async_.bulk.wait_group.read(0)
""",
        {"T": T, "INT32": _INT32},
    )
    inputs = {"output": np.zeros((4, 32), dtype=np.int32)}
    result = numsim.Engine().run(numsim.transpile(kernel, cache_dir=tmp_path), inputs)
    expected = np.zeros((4, 32), dtype=np.int32)
    expected[2] = np.arange(32)
    np.testing.assert_array_equal(result.outputs["output"], expected)
    for checker in (synccheck, racecheck):
        checker(kernel, inputs).require_clean()


def test_a_tensor_map_address_without_a_tensor_names_its_line():
    kernel = _offset_tensor_map(lambda output, n: T.reinterpret(T.uint64(4096), ty=_INT32))
    lines, first = inspect.getsourcelines(_offset_tensor_map)
    encoded = first + next(i for i, line in enumerate(lines) if "tensormap_encode_tiled" in line)
    for checker in (synccheck, racecheck):
        report = checker(kernel, _OFFSET_INPUTS)
        assert report.verdict == "incomplete"
        (finding,) = report.findings
        assert "operand data" in finding.message
        assert finding.details["source_anchor"]["source_span"]["line"] == encoded


def _typed_host_tensor_map_box(box_inner, swizzle):
    """A bfloat16 rank-2 TensorMap over a 128 x 128 source with a 64-row box."""

    @T.function
    def kernel(source: T.Tensor((128, 128), "bfloat16"), output: T.Tensor((32,), "int32")):
        tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
        T.cuda.tensormap_encode_tiled(
            tensor_map,
            source.data,
            128,
            128,
            256,
            box_inner,
            64,
            1,
            1,
            descriptor_dtype="bfloat16",
            rank=2,
            interleave=0,
            swizzle=swizzle,
            l2_promotion=2,
            oob_fill=0,
            force_cu_dtype=-1,
        )
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        output[lane] = lane

    return kernel


_BOX_INPUTS = {
    "source": np.zeros((128, 128), dtype=np.uint16),
    "output": np.zeros(32, dtype=np.int32),
}


@pytest.mark.parametrize(
    ("box_inner", "swizzle", "reason"),
    [
        # 128 bf16 = 256 bytes: twice the 128B swizzle span.
        (128, 3, "256 bytes .* exceeding the 128-byte span of swizzle 128B"),
        # 64 bf16 = 128 bytes: over the 64B and 32B spans.
        (64, 2, "128 bytes .* exceeding the 64-byte span of swizzle 64B"),
        (64, 1, "128 bytes .* exceeding the 32-byte span of swizzle 32B"),
        # 4 bf16 = 8 bytes: not a multiple of 16 bytes, with or without a swizzle.
        (4, 0, "8 bytes .* not a multiple of 16 bytes"),
        (4, 3, "8 bytes .* not a multiple of 16 bytes"),
    ],
)
def test_tensor_map_the_driver_rejects_is_an_error_in_every_checker(box_inner, swizzle, reason):
    kernel = _typed_host_tensor_map_box(box_inner, swizzle)
    for checker in (synccheck, racecheck):
        report = checker(kernel, dict(_BOX_INPUTS))
        assert report.verdict == "error", report.format()
        (finding,) = report.findings
        assert finding.kind == "invalid_launch"
        assert "cuTensorMapEncodeTiled rejects" in finding.message
        lines, first = inspect.getsourcelines(_typed_host_tensor_map_box)
        declared = first + next(i for i, line in enumerate(lines) if "encode_tiled" in line)
        assert finding.details["source_anchor"]["source_span"]["line"] == declared
    with pytest.raises(InvalidLaunchError, match=reason):
        numsim.transpile(kernel)


@pytest.mark.parametrize(
    ("box_inner", "swizzle"),
    # Each inner box exactly fills its swizzle span; without a swizzle the
    # inner box may be any multiple of 16 bytes.
    [(64, 3), (32, 2), (16, 1), (8, 0), (128, 0)],
)
def test_tensor_map_within_the_encode_rules_is_clean(box_inner, swizzle):
    kernel = _typed_host_tensor_map_box(box_inner, swizzle)
    for checker in (synccheck, racecheck):
        checker(kernel, dict(_BOX_INPUTS)).require_clean()


@T.function
def host_encoded_tensor_map(output: T.Tensor((32,), "int32")):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "int32",
        1,
        output.data,
        32,
        32,
        1,
        0,
        0,
        0,
        0,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    output[lane] = lane


@T.function
def host_encoded_tensor_map_store(output: T.Tensor((32,), "int32")):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "int32",
        1,
        output.data,
        32,
        32,
        1,
        0,
        0,
        0,
        0,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((32,), "int32")
    shared[lane] = lane
    T.cuda.warp_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    if lane == 0:
        T.evaluate(
            T.ptx["cp.async.bulk.tensor.1d.global.shared::cta.tile.bulk_group"](
                T.address_of(tensor_map), 0, T.address_of(shared[0])
            )
        )
        T.ptx.cp.async_.bulk.commit_group()
        T.ptx.cp.async_.bulk.wait_group.read(0)


@T.function
def host_encoded_reinterpreted_tensor_map(
    source: T.Tensor((64,), "uint8"), output: T.Tensor((32,), "uint8")
):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "uint16",
        1,
        source.data,
        32,
        32,
        1,
        0,
        0,
        0,
        0,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    output[lane] = source[lane]


@T.function
def host_encoded_offset_tensor_map(
    source: T.Tensor((32,), "uint8"), output: T.Tensor((16,), "uint8")
):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "uint8",
        1,
        T.handle_add_byte_offset(source.data, 16),
        16,
        16,
        1,
        0,
        0,
        0,
        0,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((16,), "uint8")
    barrier = T.alloc_shared((1,), "uint64")
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if lane == 0:
        T.evaluate(
            T.ptx[
                "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
            ](
                T.address_of(shared[0]),
                T.address_of(tensor_map),
                0,
                T.address_of(barrier[0]),
            )
        )
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(T.address_of(barrier[0]), 16)
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    T.cuda.warp_sync()
    if lane < 16:
        output[lane] = shared[lane]


@T.function
def host_encoded_fp4_tensor_map(
    source: T.Tensor((256,), "float4_e2m1fn"),
    output: T.Tensor((64,), "uint8"),
):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "float4_e2m1fn",
        1,
        source.data,
        256,
        128,
        1,
        0,
        0,
        0,
        0,
        13,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((64,), "uint8")
    barrier = T.alloc_shared((1,), "uint64")
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if lane == 0:
        T.evaluate(
            T.ptx[
                "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
            ](
                T.address_of(shared[0]),
                T.address_of(tensor_map),
                0,
                T.address_of(barrier[0]),
            )
        )
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(T.address_of(barrier[0]), 64)
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    T.cuda.warp_sync()
    output[lane * 2] = shared[lane * 2]
    output[lane * 2 + 1] = shared[lane * 2 + 1]


@T.function
def host_encoded_dynamic_integer_tensor_map(
    source: T.Tensor((32,), "uint8"),
    output: T.Tensor((16,), "uint8"),
    delta: T.int32,
):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "uint8",
        1,
        source.data,
        T.truncdiv(delta, T.int32(2)) + T.int32(35),
        T.floordiv(delta, T.int32(2)) + T.int32(20),
        1,
        0,
        0,
        0,
        0,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    shared = T.alloc_shared((16,), "uint8")
    barrier = T.alloc_shared((1,), "uint64")
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if lane == 0:
        T.evaluate(
            T.ptx[
                "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
            ](
                T.address_of(shared[0]),
                T.address_of(tensor_map),
                16,
                T.address_of(barrier[0]),
            )
        )
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(T.address_of(barrier[0]), 16)
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    T.cuda.warp_sync()
    if lane < 16:
        output[lane] = shared[lane]


@T.function
def host_encoded_unregistered_integer_tensor_map(source: T.Tensor((32,), "uint8"), delta: T.int32):
    tensor_map: T.let[T.Ptr(T.TensorMap())] = T.stack_alloca("tensormap", 1)
    T.call_packed(
        "runtime.cuTensorMapEncodeTiled",
        tensor_map,
        "uint8",
        1,
        source.data,
        T.bitwise_and(delta, T.int32(31)) + T.int32(1),
        16,
        1,
        0,
        0,
        0,
        0,
    )
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))


@T.function
def direct_cuda_launch(output: T.Tensor((4, 64), "int32")):
    cta_in_cluster = T.launch_thread("clusterCtaIdx.x", 2)
    global_cta = T.launch_thread("blockIdx.x", 4)
    thread = T.launch_thread("threadIdx.x", 64)
    output[global_cta, thread] = global_cta * 1000 + cta_in_cluster * 100 + thread


def test_host_encoded_tensor_map_uses_its_typed_buffer_argument(tmp_path):
    module = numsim.transpile(host_encoded_tensor_map, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"output": np.zeros(32, dtype=np.int32)})

    np.testing.assert_array_equal(result.outputs["output"], np.arange(32, dtype=np.int32))


def test_explicit_tensor_map_override_updates_its_distinct_backing(tmp_path):
    module = numsim.transpile(host_encoded_tensor_map_store, cache_dir=tmp_path)
    declared_base = np.zeros(32, dtype=np.int32)
    override_base = np.zeros(32, dtype=np.int32)
    override = numsim.TensorMap(
        base=override_base,
        global_shape=(32,),
        global_strides=(),
        box_shape=(32,),
        element_strides=(1,),
    ).numpy()

    result = numsim.Engine().run(
        module,
        {"output": declared_base, "tensor_map": override},
        outputs=("tensor_map",),
    )

    np.testing.assert_array_equal(result.outputs["tensor_map"], np.arange(32, dtype=np.int32))
    np.testing.assert_array_equal(declared_base, np.zeros(32, dtype=np.int32))


def test_host_encoded_tensor_map_is_accepted_by_native_checkers():
    inputs = {"output": np.zeros(32, dtype=np.int32)}

    sync_report = synccheck(host_encoded_tensor_map, inputs=inputs)
    race_report = racecheck(host_encoded_tensor_map, inputs=inputs)

    assert sync_report.verdict == "clean", sync_report.format()
    assert race_report.verdict == "clean", race_report.format()


def test_host_encoded_tensor_map_can_reinterpret_byte_storage(tmp_path):
    module = numsim.transpile(host_encoded_reinterpreted_tensor_map, cache_dir=tmp_path)
    source = np.arange(64, dtype=np.uint8)
    result = numsim.Engine().run(
        module,
        {
            "source": source,
            "output": np.zeros(32, dtype=np.uint8),
        },
    )

    np.testing.assert_array_equal(result.outputs["output"], source[:32])


def test_host_encoded_tensor_map_base_offset_selects_the_backing_suffix(tmp_path):
    module = numsim.transpile(host_encoded_offset_tensor_map, cache_dir=tmp_path)
    source = np.arange(32, dtype=np.uint8)
    result = numsim.Engine().run(
        module,
        {
            "source": source,
            "output": np.zeros(16, dtype=np.uint8),
        },
    )

    np.testing.assert_array_equal(result.outputs["output"], source[16:])


def test_host_encoded_fp4_tensor_map_preserves_packed_bytes(tmp_path):
    module = numsim.transpile(host_encoded_fp4_tensor_map, cache_dir=tmp_path)
    source = (np.arange(128, dtype=np.uint8) * np.uint8(29) + np.uint8(7)).astype(np.uint8)
    result = numsim.Engine().run(
        module,
        {
            "source": source,
            "output": np.zeros(64, dtype=np.uint8),
        },
    )

    np.testing.assert_array_equal(result.outputs["output"], source[:64])


def test_dynamic_tensor_map_expressions_run_in_the_loaded_artifact_prologue(tmp_path):
    module = numsim.transpile(host_encoded_dynamic_integer_tensor_map, cache_dir=tmp_path)

    # Loading imports and validates the Rust extension without any runtime
    # bindings.  The implicit descriptor is constructed only by ``run`` below.
    module.load()
    source = np.arange(1, 33, dtype=np.uint8)
    inputs = {
        "source": source,
        "output": np.zeros(16, dtype=np.uint8),
        "delta": np.int32(-7),
    }
    result = numsim.Engine().run(module, inputs)

    # The independent descriptor oracles are global_shape=32 and box_shape=16:
    # -7/2 truncates to -3 while floor division is -4. Reading at coordinate
    # 16 makes the distinction observable: an incorrect global_shape=31 would
    # zero-fill the final element as out of bounds.
    trunc_oracle = -(abs(-7) // abs(2))
    assert trunc_oracle == -3
    assert int(np.floor_divide(np.int64(-7), np.int64(2))) == -4
    np.testing.assert_array_equal(result.outputs["output"], source[16:])


def test_dynamic_tensor_map_prologue_is_shared_by_native_checkers():
    inputs = {
        "source": np.arange(1, 33, dtype=np.uint8),
        "output": np.zeros(16, dtype=np.uint8),
        "delta": np.int32(-7),
    }

    sync_report = synccheck(host_encoded_dynamic_integer_tensor_map, inputs=inputs)
    race_report = racecheck(host_encoded_dynamic_integer_tensor_map, inputs=inputs)

    assert sync_report.verdict == "clean", sync_report.format()
    assert race_report.verdict == "clean", race_report.format()


def test_host_tensor_map_integer_expressions_fail_closed_on_unregistered_nodes(tmp_path):
    with pytest.raises(UnsupportedTIRxError, match="unsupported integer operation BitwiseAnd"):
        numsim.transpile(host_encoded_unregistered_integer_tensor_map, cache_dir=tmp_path)


def test_direct_cuda_launch_coordinates_match_numsim_topology(tmp_path):
    module = numsim.transpile(direct_cuda_launch, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"output": np.zeros((4, 64), dtype=np.int32)})

    global_cta = np.arange(4, dtype=np.int32)[:, None]
    thread = np.arange(64, dtype=np.int32)[None, :]
    expected = global_cta * 1000 + (global_cta % 2) * 100 + thread
    np.testing.assert_array_equal(result.outputs["output"], expected)


def test_direct_cuda_launch_is_accepted_by_native_checkers():
    inputs = {"output": np.zeros((4, 64), dtype=np.int32)}

    sync_report = synccheck(direct_cuda_launch, inputs=inputs)
    race_report = racecheck(direct_cuda_launch, inputs=inputs)

    assert sync_report.verdict == "clean", sync_report.format()
    assert race_report.verdict == "clean", race_report.format()
