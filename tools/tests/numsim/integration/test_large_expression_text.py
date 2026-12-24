"""The source-map text of a node with a value that is written out many times."""

import time

import pytest

import tirx_kernels.tirx_lite as txl
from tests.numsim.support.manifest import device_kernel, kernel_manifest
from tirx_harness.numsim.transpiler.frontend import analyze
from tvm_tirx import ir, tirx


def doubled(value, times):
    """A few nodes per time that write ``value`` out ``2**times`` times.

    Sums and products of such a value take TVM's own simplification minutes.
    """
    for _ in range(times):
        value = (value & 7) | (value ^ 3)
    return value


def kernel_of(statements):
    @txl.kernel()
    def kernel(source: txl.Tensor((32,), "int32"), output: txl.Tensor((32,), "int32")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
        lane = txl.lane_id()
        x = txl.local_scalar("int32")
        d = txl.local_scalar("int32")
        txl.ptx.ld.global_.b32(x, source.ptr_to([lane]))
        txl.ptx.ld.global_.b32(d, source.ptr_to([31 - lane]))
        statements(output, lane, x, d)

    return getattr(kernel, "func", kernel)


def store(output, index, value):
    txl.ptx.st.global_.b32(output.ptr_to([index]), value)


def assigned(expression):
    def statements(output, lane, x, d):
        result = txl.local_scalar("int32")
        txl.assign(result, expression(x, d))
        store(output, lane, result)

    return statements


def branched(output, lane, x, d):
    with txl.if_(doubled(x * d, 10) > doubled(d, 10)), txl.then_():
        store(output, lane, doubled(x, 10) + d)


SHAPES = {
    "one_name": assigned(lambda x, d: doubled(x, 10)),
    "names_at_the_end": assigned(lambda x, d: doubled(x * 3, 10) + doubled(d, 2)),
    "select": assigned(lambda x, d: txl.Select(doubled(d, 10) > 1, doubled(x, 10), x)),
    "same_operand_twice": assigned(lambda x, d: txl.max(doubled(x, 10), doubled(x, 10) - d)),
    "cast": assigned(lambda x, d: txl.cast(txl.cast(doubled(x, 10), "float32") * 2.0, "int32")),
    "bits": assigned(lambda x, d: (doubled(x, 10) >> 3) ^ (doubled(x + d, 10) & 255)),
    "index": lambda output, lane, x, d: store(output, doubled(x, 10) % 32, d),
    "branch": branched,
    "ordinary": assigned(lambda x, d: doubled(x, 4) + d),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_text_is_the_start_of_the_whole_text(shape):
    compared = 0
    for entry in kernel_manifest(kernel_of(SHAPES[shape])).source_map:
        whole = str(entry.node).strip()
        if entry.kind in ("SeqStmt", "RegionStmt", "AttrStmt", "If", "IfThenElse"):
            continue
        assert entry.text == (whole if len(whole) <= 1000 else whole[:997] + "...")
        compared += len(whole) > 1000
    assert compared or shape == "ordinary"


def test_condition_of_a_branch_is_kept_with_its_body_left_out():
    (text,) = [
        entry.text
        for entry in kernel_manifest(kernel_of(branched)).source_map
        if entry.kind in ("If", "IfThenElse")
    ]
    assert len(text) == 1000 and "1987654321" not in text


def test_names_of_a_stored_value_are_declared_before_those_of_the_index():
    output = tirx.Var("output", tirx.TensorType((4096,), "int32"))
    x, d, other_x = (tirx.Var(name, "int32") for name in ("x", "d", "x"))
    value = doubled(x, 10)
    for stored in (d + value, value + other_x):
        store = ir.TensorStore(output, [value % 4096], stored)
        kernel = device_kernel(store, (output, x, d, other_x))
        (text,) = [e.text for e in kernel_manifest(kernel).source_map if e.kind == "TensorStore"]
        assert text == str(store).strip()[:997] + "..."


def test_a_store_that_shares_a_huge_value_with_its_index_is_not_printed_whole():
    """The whole text has 2**16 operands on each side; it would take minutes."""
    output = tirx.Var("output", tirx.TensorType((4096,), "int32"))
    x, d = tirx.Var("x", "int32"), tirx.Var("d", "int32")
    value = doubled(x, 16)
    kernel = device_kernel(ir.TensorStore(output, [value % 4096], value + d), (output, x, d))
    start = time.monotonic()
    spec = analyze(kernel, _render_script=False)
    assert time.monotonic() - start < 30
    (text,) = [e.text for e in spec.kernels[0].source_map if e.kind == "TensorStore"]
    assert len(text) == 1000 and "1987654321" not in text
