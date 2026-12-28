"""Shared binding and metadata contract for native analysis tools."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import Any, Literal

import numpy as np
import tvm_ffi

from tvm_tirx import ir, tirx

from . import second_run
from .bindings import PreparedBindings, prepare_bindings
from .errors import (
    InvalidLaunchError,
    NumSimError,
    NumSimExecutionError,
    UnsupportedTIRxError,
    is_kernel_error,
)
from .host_abi import HostAbiContract, HostBindingSlot, build_host_abi
from .transpiler.frontend import _extract_topology
from .transpiler.source_map import (
    deserialize_source_span,
    flatten_source_span,
    serialize_source_span,
    source_span_from_node,
)

NativeChecker = Literal["synccheck", "racecheck"]
_LANE_ORDER_MESSAGE = (
    "a wait inside a branch is signalled by other lanes of the same warp; the kernel ran to "
    "the end with both sides of the branch taking turns, but other orders were not checked"
)


@dataclass(frozen=True)
class NativeBindingPreparation:
    """One frozen, canonical host snapshot or an actionable input gap."""

    inputs: dict[str, Any]
    canonical_inputs: dict[str, Any]
    execution_inputs: dict[str, Any]
    input_digest: str | None
    scalar_bindings: dict[str, Any]
    missing_bindings: tuple[str, ...]
    prepared_bindings: PreparedBindings | None = dataclass_field(
        default=None, repr=False, compare=False
    )
    _identity_future: Future[tuple[str, dict[str, Any]]] | None = dataclass_field(
        default=None, repr=False, compare=False
    )

    @property
    def complete(self) -> bool:
        return not self.missing_bindings

    def resolve_identity(self) -> NativeBindingPreparation:
        if self._identity_future is None:
            return self
        input_digest, scalar_bindings = self._identity_future.result()
        return replace(
            self,
            input_digest=input_digest,
            scalar_bindings=scalar_bindings,
            _identity_future=None,
        )


@dataclass(frozen=True)
class NativeCheckerRun:
    module: Any | None
    bindings: NativeBindingPreparation | None
    payload: dict[str, Any]


def default_coverage_bounds():
    """Resolve the shared checker coverage default owned by ``api``."""

    from .api import default_coverage_bounds as shared

    return shared()


def default_resource_limits():
    """Resolve the shared checker resource default owned by ``api``."""

    from .api import default_resource_limits as shared

    return shared()


def _slot_for_alias(contract: HostAbiContract, name: str) -> HostBindingSlot | None:
    targets = contract.ambiguous_aliases.get(name)
    if targets is not None:
        raise NumSimExecutionError(
            f"native analysis input alias {name!r} is ambiguous across {list(targets)}"
        )
    canonical = contract.unique_aliases.get(name)
    return None if canonical is None else contract.slot(canonical)


def _validate_explicit_binding(slot: HostBindingSlot, name: str, value: Any) -> None:
    if slot.kind in {"buffer", "pointer", "tensor_map"}:
        if not isinstance(value, np.ndarray):
            raise NumSimExecutionError(f"native analysis input {name!r} must be a NumPy array")
        return
    if isinstance(value, np.ndarray):
        raise NumSimExecutionError(f"native analysis scalar input {name!r} has a buffer value")


def _canonicalize_inputs(contract: HostAbiContract, inputs: dict[str, Any]) -> dict[str, Any]:
    canonical: dict[str, Any] = {}
    selected_names: dict[str, str] = {}
    for name, value in inputs.items():
        if not isinstance(name, str):
            raise TypeError("native analysis input names must be strings")
        slot = _slot_for_alias(contract, name)
        if slot is None:
            raise NumSimExecutionError(
                f"native analysis input {name!r} is unknown; expected one of "
                f"{list(contract.known_aliases)}"
            )
        previous = selected_names.get(slot.canonical_name)
        if previous is not None:
            raise NumSimExecutionError(
                f"native analysis binding {slot.canonical_name!r} was supplied through "
                f"both {previous!r} and {name!r}"
            )
        _validate_explicit_binding(slot, name, value)
        canonical[slot.canonical_name] = value
        selected_names[slot.canonical_name] = name
    return canonical


def prepare_native_bindings(
    module: Any,
    *,
    inputs: dict[str, Any] | None,
    evidence_inputs: dict[str, Any] | None = None,
    supplemental_scalar_dtypes: dict[str, str] | None = None,
    _defer_identity: bool = False,
) -> NativeBindingPreparation:
    """Freeze the exact concrete inputs for one native checker execution."""

    contract = build_host_abi(module.spec)
    if inputs is not None and not isinstance(inputs, dict):
        raise TypeError("native analysis inputs must be a dict or None")
    public_inputs = dict(inputs or {})
    public_evidence_inputs = dict(public_inputs if evidence_inputs is None else evidence_inputs)
    supplemental_scalar_dtypes = dict(supplemental_scalar_dtypes or {})

    canonical = _canonicalize_inputs(contract, public_inputs)
    supplemental_inputs = {
        name: public_evidence_inputs[name]
        for name in supplemental_scalar_dtypes
        if name in public_evidence_inputs
    }
    missing_supplemental = tuple(
        sorted(supplemental_scalar_dtypes.keys() - supplemental_inputs.keys())
    )
    if missing_supplemental:
        raise NumSimExecutionError(
            "native analysis launch scalar bindings disappeared before execution: "
            f"{list(missing_supplemental)}"
        )
    collision = tuple(sorted(canonical.keys() & supplemental_inputs.keys()))
    if collision:
        raise NumSimExecutionError(
            "native analysis launch scalar bindings collide with artifact bindings: "
            f"{list(collision)}"
        )
    supplemental_prepared = prepare_bindings(
        supplemental_inputs,
        expected_scalar_dtypes=supplemental_scalar_dtypes,
    )
    evidence_canonical = {**canonical, **supplemental_inputs}
    required = {
        slot.canonical_name
        for slot in contract.slots
        if slot.canonical_name not in contract.implicit_tensor_map_names
    }
    missing = tuple(sorted(required - canonical.keys()))
    if missing:
        return NativeBindingPreparation(
            inputs=public_evidence_inputs,
            canonical_inputs=evidence_canonical,
            execution_inputs=canonical,
            input_digest=None,
            scalar_bindings=copy.deepcopy(supplemental_prepared.identity_payload()["scalars"]),
            missing_bindings=missing,
            prepared_bindings=None,
            _identity_future=None,
        )

    prepared = prepare_bindings(
        canonical,
        expected_scalar_dtypes=contract.scalar_dtypes,
        expected_buffer_dtypes=contract.buffer_dtypes,
        expected_tensor_map_names=contract.bound_tensor_map_names(canonical),
    ).freeze()
    identity_prepared = replace(
        prepared,
        scalars={**prepared.scalars, **supplemental_prepared.scalars},
    )
    if _defer_identity:
        identity_future = _deferred_native_binding_identity(identity_prepared)
        digest = None
        scalar_bindings = {}
    else:
        digest, scalar_bindings = _native_binding_identity(identity_prepared)
        identity_future = None
    return NativeBindingPreparation(
        inputs=public_evidence_inputs,
        canonical_inputs=evidence_canonical,
        execution_inputs=canonical,
        input_digest=digest,
        scalar_bindings=scalar_bindings,
        missing_bindings=(),
        prepared_bindings=prepared,
        _identity_future=identity_future,
    )


def _specialize(func: Any, bindings: dict[Any, Any]) -> Any:
    """Drop the bound parameters and substitute each bound value everywhere,
    including tensor types and layouts, as TVM's Function.specialize did."""

    params = [parameter for parameter in func.params if parameter not in bindings]
    return tvm_ffi.structural_map(
        tirx.Function(params, func.body, func.ret_type, func.attrs, func.loc),
        [(tirx.Var, lambda var: bindings.get(var, var))],
    )


def _concretize_checker_shapes(
    func: Any,
    inputs: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any] | None, dict[str, str]]:
    """Bind symbolic buffer dimensions before the frontend inspects layouts."""

    if not isinstance(inputs, dict) or not hasattr(func, "params"):
        return func, inputs, {}
    buffers = {
        str(parameter.name): parameter
        for parameter in func.params
        if tirx.is_tensor_var(parameter)
        and str(parameter.name) in inputs
        and any(isinstance(extent, tirx.Var) for extent in parameter.ty.shape)
    }
    if not buffers:
        return func, inputs, {}
    # Reuse the runtime's logical shapes, including packed float4 storage.
    prepared = prepare_bindings(
        {name: inputs[name] for name in buffers},
        expected_buffer_dtypes={name: str(param.ty.dtype) for name, param in buffers.items()},
    )
    bindings: dict[Any, Any] = {}
    for name, parameter in buffers.items():
        ty = parameter.ty
        shape = prepared.buffers[name].shape
        if len(shape) != len(ty.shape):
            raise NumSimExecutionError(
                f"native analysis buffer {name!r} has rank {len(shape)}, expected {len(ty.shape)}"
            )
        # Non-variable dimensions and all non-shape metadata stay intact.
        for extent, size in zip(ty.shape, shape, strict=True):
            if not isinstance(extent, tirx.Var):
                continue
            bound = bindings.setdefault(extent, ir.IntImm(str(extent.ty.dtype), size))
            if bound.value != size:
                raise NumSimExecutionError(
                    f"native analysis input shapes disagree: {str(extent.name)!r} is "
                    f"{bound.value} and {size}"
                )
    # An explicit scalar may also be a buffer dimension. Keep its supplied value
    # as a constraint so a conflicting scalar/array pair cannot be specialized away.
    scalar_dtypes = {
        str(parameter.name): str(parameter.ty.dtype)
        for parameter in func.params
        if not tirx.is_tensor_var(parameter)
        and not isinstance(parameter.ty, ir.PtrType)
        and any(parameter.same_as(extent) for buf in buffers.values() for extent in buf.ty.shape)
        and str(parameter.name) in inputs
    }
    scalar_values = prepare_bindings(
        {name: inputs[name] for name in scalar_dtypes}, expected_scalar_dtypes=scalar_dtypes
    ).scalars
    specialized = _specialize(func, bindings)
    for name, parameter in buffers.items():
        for extent, size in zip(parameter.ty.shape, prepared.buffers[name].shape, strict=True):
            if isinstance(extent, tirx.Var) and str(extent.name) in scalar_values:
                if scalar_values[str(extent.name)].value != size:
                    raise NumSimExecutionError(
                        f"native analysis shape {str(extent.name)!r} disagrees with scalar input"
                    )
    execution_inputs = dict(inputs)
    for name in scalar_dtypes:
        execution_inputs.pop(name)
    return specialized, execution_inputs, scalar_dtypes


def _concretize_checker_launch(
    func: Any,
    inputs: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any] | None, dict[str, str]]:
    """Specialize only scalar inputs required to determine the concrete launch."""

    if inputs is None or not isinstance(inputs, dict) or not hasattr(func, "params"):
        return func, inputs, {}

    scalar_parameters = {
        str(parameter.name): parameter
        for parameter in func.params
        if not tirx.is_tensor_var(parameter) and not isinstance(parameter.ty, ir.PtrType)
    }
    provided: dict[Any, int | float | bool] = {}
    for name, parameter in scalar_parameters.items():
        if name not in inputs:
            continue
        value = inputs[name]
        if isinstance(value, np.ndarray):
            raise NumSimExecutionError(f"native analysis scalar input {name!r} has a buffer value")
        prepared = prepare_bindings(
            {name: value},
            expected_scalar_dtypes={name: str(parameter.ty.dtype)},
        )
        try:
            provided[parameter] = prepared.scalars[name].value
        except KeyError as error:
            raise NumSimExecutionError(
                f"native analysis scalar input {name!r} is not a scalar value"
            ) from error
    if not provided:
        return func, inputs, {}

    concrete_topology = _extract_topology(func, provided)
    required = dict(provided)
    for parameter in provided:
        candidate = {key: value for key, value in required.items() if not key.same_as(parameter)}
        try:
            candidate_topology = _extract_topology(func, candidate)
        except UnsupportedTIRxError:
            continue
        if candidate_topology == concrete_topology:
            required = candidate

    if not required:
        return func, inputs, {}

    specialized = _specialize(
        func,
        {
            parameter: tirx.const(value, str(parameter.ty.dtype))
            for parameter, value in required.items()
        },
    )
    execution_inputs = dict(inputs)
    supplemental_scalar_dtypes: dict[str, str] = {}
    for parameter in required:
        name = str(parameter.name)
        execution_inputs.pop(name)
        supplemental_scalar_dtypes[name] = str(parameter.ty.dtype)
    return specialized, execution_inputs, supplemental_scalar_dtypes


def _native_binding_identity(
    prepared: PreparedBindings,
    *,
    before_first_data_hash: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    identity = prepared.identity_payload(
        _before_first_data_hash=before_first_data_hash,
    )
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest, copy.deepcopy(identity["scalars"])


def _deferred_native_binding_identity(
    prepared: PreparedBindings,
) -> Future[tuple[str, dict[str, Any]]]:
    future: Future[tuple[str, dict[str, Any]]] = Future()
    hash_started = threading.Event()

    def resolve() -> None:
        try:
            future.set_result(
                _native_binding_identity(
                    prepared,
                    before_first_data_hash=hash_started.set,
                )
            )
        except BaseException as error:
            future.set_exception(error)
        finally:
            hash_started.set()

    threading.Thread(
        target=resolve,
        name="racecheck-input-identity",
        daemon=True,
    ).start()
    hash_started.wait()
    return future


def _name_never_written_owned(payload: dict[str, Any], bindings: NativeBindingPreparation) -> None:
    """Replace the engine's allocation indices by ``never_written_buffers``, the buffers no
    thread wrote to. Only a run of the whole launch that reached its end can name any."""

    indices = set(payload.pop("never_written_allocations", ()))
    scope = payload.get("analysis_scope") or {}
    whole = scope.get("selected_warp_count") == scope.get("total_warp_count")
    prepared = bindings.prepared_bindings
    if prepared is None or not whole or payload.get("execution_error") or payload.get("incomplete"):
        return
    names = [name for name, buffer in prepared.buffers.items() if buffer.allocation in indices]
    if names:
        payload["never_written_buffers"] = names


def _attach_native_metadata_owned(
    payload: dict[str, Any], module: Any, bindings: NativeBindingPreparation
) -> dict[str, Any]:
    """Attach metadata to a freshly produced payload whose ownership is transferred here."""

    _attach_native_source_evidence_owned(payload, module)
    metadata = native_evidence_metadata(module, bindings)
    payload["engine"] = metadata["engine"]
    payload["input"] = metadata["input"]
    return payload


def _attach_native_source_evidence_owned(payload: dict[str, Any], module: Any) -> None:
    """Attach the best available operation or kernel evidence to native diagnostics."""

    diagnostic_records = list(_native_diagnostic_records(payload))
    if isinstance(sync := payload.get("sync"), dict):  # racecheck's synchronization findings
        diagnostic_records += _native_diagnostic_records(sync)
    if payload.get("verdict") == "clean" and not diagnostic_records:
        return

    sites = {
        (kernel_index, source.op_id): source.site()
        for kernel_index, kernel in enumerate(module.spec.kernels)
        for source in kernel.source_map
    }

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            kernel_index = value.get("kernel_index")
            source_op_id = value.get("source_op_id")
            if (
                isinstance(kernel_index, int)
                and not isinstance(kernel_index, bool)
                and isinstance(source_op_id, int)
                and not isinstance(source_op_id, bool)
            ):
                source = sites.get((kernel_index, source_op_id))
                if source is not None:
                    value.setdefault("source", copy.deepcopy(source))
            for key, child in tuple(value.items()):
                if key != "source":
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    nodes = {
        (kernel_index, source.op_id): source.node
        for kernel_index, kernel in enumerate(module.spec.kernels)
        for source in kernel.source_map
    }
    for write in payload.get("same_value_writes", ()):
        write["constant"] = all(
            _stores_constant(nodes.get((operation["kernel_index"], operation["source_op_id"])))
            for operation in (write["prior"]["operation"], write["current"]["operation"])
        )

    for _, details in diagnostic_records:
        visit(details)
        _name_nearest_shared_view(details, module.spec.kernels, _payload_phase_index(payload))
        _name_index_outside_view(details, module.spec.kernels)
        _name_matrix_row_lanes(details)

    anchors = {
        kernel_index: _kernel_source_anchor(kernel_index, kernel)
        for kernel_index, kernel in enumerate(module.spec.kernels)
    }
    if not anchors:
        raise NumSimExecutionError("native analysis cannot report diagnostics without a kernel")
    default_kernel_index = _payload_phase_index(payload)
    default_anchor = anchors.get(default_kernel_index, anchors[min(anchors)])
    payload.setdefault("source_anchor", copy.deepcopy(default_anchor))

    for field, details in diagnostic_records:
        if not _native_diagnostic_has_source_line(details):
            kernel_index = _first_kernel_index(details)
            details["source_anchor"] = copy.deepcopy(anchors.get(kernel_index, default_anchor))
        if not _native_diagnostic_has_source_line(details):
            kind = details.get("kind", field)
            raise NumSimExecutionError(
                f"native {field} diagnostic {kind!r} has no structured source line"
            )


def _stores_constant(node: Any) -> bool:
    """Whether a store writes literals, the same value whatever the inputs hold."""

    if isinstance(node, ir.TensorStore):
        values = [node.value]
    elif isinstance(node, ir.Call) and getattr(node.op, "name", None) in (
        "tirx.ptx.st",
        "tirx.ptx.st_vec",
    ):
        # The address, the values and further operands, then the modifiers.
        values = [arg for arg in list(node.args)[1:] if not isinstance(arg, ir.StringImm)]
    else:
        return False

    def literal(value: Any) -> bool:
        while isinstance(value, ir.prim.Cast):
            value = value.value
        return isinstance(value, (ir.IntImm, ir.FloatImm))

    return bool(values) and all(literal(value) for value in values)


_NEAREST_SHARED_VIEW = re.compile(r"the nearest declared view is bytes \[(\d+), (\d+)\)")


def _name_nearest_shared_view(details: dict[str, Any], kernels: Any, default_index: int) -> None:
    """Name the shared-memory view a stray shared address is nearest to.

    The engine knows a view only by its byte range; the kernel's manifest lists
    the declared views by name at the same offsets.
    """

    message = details.get("message")
    if not isinstance(message, str) or (match := _NEAREST_SHARED_VIEW.search(message)) is None:
        return
    kernel_index = _first_kernel_index(details)
    if kernel_index is None:
        kernel_index = default_index
    if not 0 <= kernel_index < len(kernels):
        return
    start, end = int(match[1]), int(match[2])
    kernel = kernels[kernel_index]
    views = [
        (name, op_id)
        for name, offset, length, op_id in getattr(kernel, "shared_views", ())
        if offset == start and length == end - start
    ]
    if not views:
        return
    named = [_shared_view_name(kernel, name, op_id) for name, op_id in views]
    details["message"] = (
        f"{message[: match.start()]}the nearest declared view is "
        f"{' or '.join(dict.fromkeys(named))} at bytes [{start}, {end}){message[match.end():]}"
    )


def _shared_view_name(kernel: Any, name: str, op_id: int | None, *, by_line: bool = False) -> str:
    """The view's name and declaration line, or with ``by_line`` the line alone."""

    declaration = (
        kernel.source_map[op_id]
        if isinstance(op_id, int) and 0 <= op_id < len(kernel.source_map)
        else None
    )
    leaves = flatten_source_span(declaration.span if declaration is not None else None)
    if not leaves:
        return f"`{name}`"
    place = f"declared at {leaves[0].source_name.rsplit('/', 1)[-1]}:{leaves[0].line}"
    return f"the array {place}" if by_line else f"`{name}` ({place})"


def _name_index_outside_view(details: dict[str, Any], kernels: Any) -> None:
    """Say when a racing access is outside the shared array that it indexes.

    Such an access reaches another array, so the race is between operations on
    two arrays. The finding itself shows only byte ranges.
    """

    overlap = details.get("overlap")
    if details.get("kind") != "data_race" or not isinstance(overlap, dict):
        return
    start, end = overlap["byte_offset"], overlap["byte_end"]
    indexed = {}
    for key in ("prior", "current"):
        access = details.get(key)
        if not isinstance(access, dict) or access.get("space") != "shared":
            return
        operation = access.get("operation") or {}
        kernel_index = operation.get("kernel_index")
        if not isinstance(kernel_index, int) or not 0 <= kernel_index < len(kernels):
            return
        kernel = kernels[kernel_index]
        views = getattr(kernel, "shared_views", ())
        # A copy reads its source and writes its destination.
        other_role = "destination" if access.get("access_kind") == "read" else "source"
        positions = [
            position
            for op_id, position, role in getattr(kernel, "shared_accesses", ())
            if op_id == operation.get("source_op_id") and role != other_role
        ]
        indexed[key] = (kernel, views, views[positions[0]] if len(positions) == 1 else None)

    def holds(view: Any) -> bool:
        return view[1] <= start and end <= view[1] + view[2]

    for key, other in (("prior", "current"), ("current", "prior")):
        kernel, views, view = indexed[key]
        if view is None or not (end <= view[1] or view[1] + view[2] <= start):
            continue
        name, offset, length, op_id = view
        access = details[key]
        access["indexed_view"] = {"name": name, "byte_offset": offset, "byte_len": length}
        # Views can overlap: prefer the one that the other access indexes.
        other_kernel, _, other_view = indexed[other]
        if other_kernel is kernel and other_view is not None and holds(other_view):
            holder = other_view
        else:
            holder = min(filter(holds, views), key=lambda each: each[2], default=None)
        # `smem_pool` gives all its arrays one name; their lines differ.
        by_line = holder is not None and holder[0] == name
        indexes = _shared_view_name(kernel, name, op_id, by_line=by_line)
        lies_in = ""
        if holder is not None:
            lies_in = f", in {_shared_view_name(kernel, holder[0], holder[3], by_line=by_line)}"
        if isinstance(details.get("message"), str):
            details["message"] += (
                f"; the {access.get('access_kind')} by warp "
                f"{access['operation'].get('global_warp_id')} lane {access.get('lane')} indexes "
                f"{indexes}, bytes [{offset}, {offset + length}); the race is outside it{lies_in}"
            )


_MATRIX_SHAPE = re.compile(r'"(m8n8|m8n16|m16n16|m16n8)", "x([124])", "(trans)?"')


def _matrix_row_lanes(operation: dict[str, Any], lane: int) -> list[int] | None:
    """The lanes whose address operands name the rows ``lane`` accesses, or None.

    ``ldmatrix`` and ``stmatrix`` take one row address from each lane, while a
    lane's register holds elements of other lanes' rows. The engine records an
    access under the lane of the register. Other instructions need no such note:
    their address is an operand of the recorded lane, or the same for the warp.
    """

    source = operation.get("source") or {}
    op_name = source.get("op_name") or ""
    if not op_name.startswith(("tirx.ptx.ldmatrix", "tirx.ptx.stmatrix")):
        return None
    if (match := _MATRIX_SHAPE.search(source.get("source_text") or "")) is None:
        return None
    shape, matrices, transposed = match[1], int(match[2]), match[3] is not None
    if shape == "m16n16":
        # Two registers per matrix, each with four elements of one column.
        starts, rows = range(0, 16 * matrices, 16), range(lane % 4 * 4, lane % 4 * 4 + 4)
    elif transposed:
        starts, rows = range(0, 8 * matrices, 8), range(lane % 4 * 2, lane % 4 * 2 + 2)
    else:
        starts, rows = range(0, 8 * matrices, 8), range(lane // 4, lane // 4 + 1)
    return [start + row for start in starts for row in rows]


def _name_matrix_row_lanes(details: dict[str, Any]) -> None:
    """Say which lanes give the row address of a matrix load or store in a race."""

    for key in ("prior", "current"):
        access = details.get(key)
        if not isinstance(access, dict) or not isinstance(access.get("operation"), dict):
            continue
        operation, lane = access["operation"], access.get("lane")
        if not isinstance(lane, int) or (lanes := _matrix_row_lanes(operation, lane)) is None:
            continue
        access["row_address_lanes"] = lanes
        if lanes == [lane] or not isinstance(details.get("message"), str):
            continue
        *rest, last = map(str, lanes)
        named = f"lanes {', '.join(rest)} or {last}" if rest else f"lane {last}"
        verb = "writes" if access.get("access_kind") == "write" else "receives"
        details["message"] += (
            f"; the data warp {operation.get('global_warp_id')} lane {lane} {verb} is in a row "
            f"whose address is the operand of {named}"
        )


def _serialized_source_span_has_line(value: Any) -> bool:
    try:
        return bool(flatten_source_span(deserialize_source_span(value)))
    except ValueError:
        return False


def _native_diagnostic_has_source_line(value: Any) -> bool:
    if isinstance(value, dict):
        if _serialized_source_span_has_line(value.get("source_span")) or (
            isinstance(value.get("source_text"), str) and value["source_text"].strip()
        ):
            return True
        return any(
            _native_diagnostic_has_source_line(child)
            for key, child in value.items()
            if key != "source_span"
        )
    if isinstance(value, (list, tuple)):
        return any(_native_diagnostic_has_source_line(child) for child in value)
    return False


def _kernel_source_anchor(kernel_index: int, kernel: Any) -> dict[str, Any]:
    for source in reversed(kernel.source_map):
        span = serialize_source_span(source.span)
        if _serialized_source_span_has_line(span):
            return {
                "scope": "kernel",
                "kernel_index": kernel_index,
                "source_text": f"kernel {kernel.name}",
                "source_span": span,
            }
    return {
        "scope": "kernel",
        "kernel_index": kernel_index,
        "source_text": f"kernel {kernel.name}",
        "source_span": None,
    }


def _payload_phase_index(payload: dict[str, Any]) -> int:
    phase = payload.get("phase")
    if isinstance(phase, dict):
        index = phase.get("index")
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            return index
    return 0


def _first_kernel_index(value: Any) -> int | None:
    if isinstance(value, dict):
        kernel_index = value.get("kernel_index")
        if (
            isinstance(kernel_index, int)
            and not isinstance(kernel_index, bool)
            and kernel_index >= 0
        ):
            return kernel_index
        for child in value.values():
            if (kernel_index := _first_kernel_index(child)) is not None:
                return kernel_index
    elif isinstance(value, (list, tuple)):
        for child in value:
            if (kernel_index := _first_kernel_index(child)) is not None:
                return kernel_index
    return None


def _native_diagnostic_records(payload: dict[str, Any]):
    has_typed_error = False
    for field, fallback_key in (
        ("findings", "finding"),
        ("advisories", "advisory"),
        ("same_value_writes", "write"),
        ("incomplete", "reason"),
    ):
        values = payload.get(field)
        if not isinstance(values, list):
            continue
        for index, value in enumerate(values):
            if not isinstance(value, dict):
                value = {fallback_key: value}
                values[index] = value
            if field == "findings" and value.get("status") == "error":
                has_typed_error = True
            yield field, value
    execution_error = payload.get("execution_error")
    if isinstance(execution_error, dict) and not has_typed_error:
        yield "execution_error", execution_error


def _outermost_source_span(body: Any) -> dict[str, Any] | None:
    """The first located node of ``body`` in reverse post-order.

    tvm-tirx records locations on statements, not on a function or its root
    sequence. Reverse post-order visits the root and then its last child first,
    so this is the last located top-level statement -- for a kernel, its
    ``device_entry`` -- the same choice ``_kernel_source_anchor`` makes from the
    post-order source map.
    """

    from .transpiler.native_frontend import post_order_nodes

    for node in reversed(list(post_order_nodes(body))):
        span = serialize_source_span(source_span_from_node(node))
        if _serialized_source_span_has_line(span):
            return span
    return None


def _primfunc_source_anchor(func: Any, *, kernel_index: int = 0) -> dict[str, Any] | None:
    body = getattr(func, "body", None)
    if body is not None:
        span = _outermost_source_span(body)
        if _serialized_source_span_has_line(span):
            name = getattr(func, "__name__", None)
            attrs = getattr(func, "attrs", None)
            if attrs is not None:
                try:
                    name = str(attrs["global_symbol"])
                except (KeyError, TypeError):
                    pass
            return {
                "scope": "kernel",
                "kernel_index": kernel_index,
                "source_text": f"kernel {name or kernel_index}",
                "source_span": span,
            }

    if isinstance(func, (list, tuple)):
        for index, candidate in enumerate(func):
            if (anchor := _primfunc_source_anchor(candidate, kernel_index=index)) is not None:
                return anchor

    functions = getattr(func, "functions", None)
    if functions is not None:
        try:
            candidates = functions.values()
        except AttributeError:
            candidates = ()
        for index, candidate in enumerate(candidates):
            if (anchor := _primfunc_source_anchor(candidate, kernel_index=index)) is not None:
                return anchor
    return None


def native_evidence_metadata(module: Any, bindings: NativeBindingPreparation) -> dict[str, Any]:
    """Return engine and concrete-input identity without changing a strict payload."""

    return {
        "engine": {
            "mode": "native",
            "artifact_key": module.cache_key,
        },
        "input": {
            "digest": bindings.input_digest,
            "bindings": sorted(bindings.canonical_inputs),
            "scalars": copy.deepcopy(bindings.scalar_bindings),
        },
    }


def native_binding_incomplete_payload(
    checker: NativeChecker, module: Any, bindings: NativeBindingPreparation
) -> dict[str, Any]:
    """Return a typed fail-closed result when concrete native inputs are absent."""

    if bindings.complete:
        raise ValueError("native binding incomplete payload requires an incomplete preparation")
    kernel = module.spec.kernels[0]
    topology = kernel.topology
    details = {
        "kind": "analysis_incomplete",
        "reason": "missing_input_bindings",
        "message": "native analysis requires complete concrete bindings before execution",
        "bindings": list(bindings.missing_bindings),
    }
    payload: dict[str, Any] = {
        "schema_version": 3,
        "phase": {
            "index": 0,
            "name": kernel.name,
            "topology": {
                "clusters": topology.clusters,
                "ctas_per_cluster": topology.ctas_per_cluster,
                "warps_per_cta": topology.warps_per_cta,
                "warp_count": topology.warp_count,
                **(
                    {"threads_per_cta": topology.threads_per_cta}
                    if topology.threads_per_cta is not None and topology.threads_per_cta % 32
                    else {}
                ),
            },
        },
        "analysis_scope": {
            "kind": "full_launch",
            "selected_warp_count": topology.warp_count,
            "total_warp_count": topology.warp_count,
        },
        "verdict": "incomplete",
        "findings": [],
        "advisories": [],
        "incomplete": [details],
        "stats": {"available": False},
        "execution_error": None,
        "coverage": {
            "status": "not_started",
            "eligible_for_clean": False,
            "termination": {"kind": "missing_input_bindings"},
        },
    }
    if checker == "synccheck":
        payload["effects"] = []
    else:
        payload.update(
            {
                "execution_model": "direct_online_vc",
                "sync": {
                    "verdict": "incomplete",
                    "findings": [],
                    "incomplete": [],
                    "effects": [],
                },
                "access_count": 0,
                "accesses_complete": False,
                "accesses": [],
            }
        )
    return _attach_native_metadata_owned(payload, module, bindings)


def _frontend_incomplete_payload(
    checker: NativeChecker,
    error: UnsupportedTIRxError,
    *,
    source_anchor: dict[str, Any] | None,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "kind": "analysis_incomplete",
        "reason": "native_frontend_unsupported",
        "message": str(error),
    }
    # Prefer the span of the node that made the kernel unsupported. The finding
    # is about that node, so nothing here needs a whole-function anchor to
    # exist first -- a kernel whose root statement carries no span (any caller
    # that recomposed it) still gets a located, structured report.
    node_span = serialize_source_span(getattr(error, "source_span", None))
    if _serialized_source_span_has_line(node_span):
        details["source_anchor"] = {
            "scope": "operation",
            "kernel_index": 0,
            "source_text": str(error),
            "source_span": node_span,
        }
    elif source_anchor is not None and _native_diagnostic_has_source_line(source_anchor):
        details["source_anchor"] = copy.deepcopy(source_anchor)
    return _not_started_payload(
        checker,
        verdict="incomplete",
        findings=[],
        incomplete=[details],
        termination="native_frontend_unsupported",
        source_anchor=source_anchor,
    )


def _invalid_launch_payload(
    checker: NativeChecker,
    error: InvalidLaunchError,
    *,
    source_anchor: dict[str, Any] | None,
) -> dict[str, Any]:
    """An ``error`` verdict for a launch CUDA rejects before any CTA runs."""

    details: dict[str, Any] = {
        "kind": "invalid_launch",
        "status": "error",
        "message": str(error),
    }
    launch_span = serialize_source_span(error.source_span)
    if _serialized_source_span_has_line(launch_span):
        details["source_anchor"] = {
            "scope": "launch",
            "kernel_index": 0,
            "source_text": "launch",
            "source_span": launch_span,
        }
    elif source_anchor is not None and _native_diagnostic_has_source_line(source_anchor):
        details["source_anchor"] = copy.deepcopy(source_anchor)
    return _not_started_payload(
        checker,
        verdict="error",
        findings=[details],
        incomplete=[],
        termination="invalid_launch",
        source_anchor=source_anchor,
    )


def _not_started_payload(
    checker: NativeChecker,
    *,
    verdict: str,
    findings: list[dict[str, Any]],
    incomplete: list[dict[str, Any]],
    termination: str,
    source_anchor: dict[str, Any] | None,
) -> dict[str, Any]:
    """A payload for a kernel the frontend settled before any execution."""

    payload: dict[str, Any] = {
        "schema_version": 3,
        "verdict": verdict,
        "findings": findings,
        "advisories": [],
        "incomplete": incomplete,
        "stats": {"available": False},
        "execution_error": None,
        "coverage": {
            "status": "not_started",
            "eligible_for_clean": False,
            "termination": {"kind": termination},
        },
        "engine": {
            "mode": "native",
            "artifact_key": None,
        },
        "input": {"digest": None, "bindings": [], "scalars": {}},
        "source_anchor": copy.deepcopy(source_anchor),
    }
    if checker == "synccheck":
        payload["effects"] = []
    else:
        payload.update(
            {
                "execution_model": "direct_online_vc",
                "sync": {
                    "verdict": verdict,
                    "findings": [],
                    "incomplete": [],
                    "effects": [],
                },
                "access_count": 0,
                "accesses_complete": False,
                "accesses": [],
            }
        )
    return payload


def transpile_native_checker_artifact(
    checker: NativeChecker,
    func: Any,
    *,
    cache_dir: Any | None = None,
) -> Any:
    """Transpile with the artifact policy used by production native analysis."""

    from .api import transpile

    return transpile(
        func,
        cache_dir=cache_dir,
        _default_generated_opt_level=None,
        _analysis_checker=checker,
    )


def _run_native_checker(
    checker: NativeChecker,
    func: Any,
    *,
    inputs: dict[str, Any] | None,
    coverage_bounds: Any | None = None,
    resource_limits: Any | None = None,
    subset: Any | None = None,
    cache_dir: Any | None = None,
    max_workers: int | Literal["auto"] = 8,
    max_polls: int | None = None,
    max_transitions: int | None = None,
    native_loop_iteration_budget: int = 1_000_000,
    native_loop_reschedule_quantum: int = 64,
    after_build: Callable[[], Any] = lambda: None,
) -> NativeCheckerRun:
    """Transpile once and run one native checker with no implicit fallback.

    ``after_build`` is called when the artifact is built, before anything runs.
    """

    from .api import Engine

    try:
        shaped_func, shaped_inputs, shape_scalar_dtypes = _concretize_checker_shapes(func, inputs)
        concrete_func, execution_inputs, launch_scalar_dtypes = _concretize_checker_launch(
            shaped_func, shaped_inputs
        )
        launch_scalar_dtypes = {**shape_scalar_dtypes, **launch_scalar_dtypes}
        module = transpile_native_checker_artifact(checker, concrete_func, cache_dir=cache_dir)
    except InvalidLaunchError as error:
        return NativeCheckerRun(
            module=None,
            bindings=None,
            payload=_invalid_launch_payload(
                checker, error, source_anchor=_primfunc_source_anchor(func)
            ),
        )
    except UnsupportedTIRxError as error:
        return NativeCheckerRun(
            module=None,
            bindings=None,
            payload=_frontend_incomplete_payload(
                checker, error, source_anchor=_primfunc_source_anchor(func)
            ),
        )
    if len(module.spec.kernels) != 1:
        error = UnsupportedTIRxError(
            "public native analysis currently requires exactly one kernel phase"
        )
        return NativeCheckerRun(
            module=None,
            bindings=None,
            payload=_frontend_incomplete_payload(
                checker,
                error,
                source_anchor=_kernel_source_anchor(0, module.spec.kernels[0]),
            ),
        )
    after_build()

    bindings = prepare_native_bindings(
        module,
        inputs=execution_inputs,
        evidence_inputs=inputs,
        supplemental_scalar_dtypes=launch_scalar_dtypes,
        _defer_identity=checker == "racecheck",
    )
    if not bindings.complete:
        return NativeCheckerRun(
            module=module,
            bindings=bindings,
            payload=native_binding_incomplete_payload(checker, module, bindings),
        )

    engine = Engine(
        max_workers=max_workers,
        native_loop_iteration_budget=native_loop_iteration_budget,
        native_loop_reschedule_quantum=native_loop_reschedule_quantum,
    )
    if checker == "racecheck":
        result = engine.run_racecheck_phase(
            module,
            bindings.execution_inputs,
            phase_index=0,
            subset=subset,
            inspect_accesses=False,
            max_polls=max_polls,
            max_transitions=max_transitions,
            _prepared_bindings=bindings.prepared_bindings,
        )
        payload = getattr(result, "payload", None)
        if not isinstance(payload, dict):
            payload = result.to_dict()
        _name_never_written_owned(payload, bindings)
        bindings = bindings.resolve_identity()
        return NativeCheckerRun(
            module=module,
            bindings=replace(bindings, prepared_bindings=None),
            payload=_attach_native_metadata_owned(payload, module, bindings),
        )

    coverage_bounds = coverage_bounds or default_coverage_bounds()
    resource_limits = resource_limits or default_resource_limits()
    run = getattr(engine, "run_synccheck_phase", None)
    if run is None:
        raise NumSimExecutionError("native engine does not expose production synccheck execution")
    result = run(
        module,
        bindings.execution_inputs,
        coverage_bounds=coverage_bounds,
        resource_limits=resource_limits,
        phase_index=0,
        subset=subset,
        max_polls=max_polls,
        max_transitions=max_transitions,
        _prepared_bindings=bindings.prepared_bindings,
    )
    payload = getattr(result, "payload", None)
    if not isinstance(payload, dict):
        payload = result.to_dict()
    _name_never_written_owned(payload, bindings)
    return NativeCheckerRun(
        module=module,
        bindings=replace(bindings, prepared_bindings=None),
        payload=_attach_native_metadata_owned(payload, module, bindings),
    )


def _stuck(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The deadlock this execution ended in, when nothing else was found.

    A deadlock among ``findings`` is one synccheck derived for another order of an
    execution that finished; a second execution could not take it back.
    """

    error = payload.get("execution_error")
    if not isinstance(error, dict) or error.get("kind") != "deadlock" or payload.get("findings"):
        return None
    return error


def _has_lane_groups(checker: NativeChecker, source: Any) -> bool:
    """Whether the split build of ``source`` differs from its normal one."""

    from .transpiler.compile_cache import compile_module_cached

    _spec, generated = compile_module_cached(source, analysis_capable=True, analysis_checker=checker)
    return "control::run_lane_groups(" in generated


def _lane_order_incomplete_payload(payload: dict[str, Any], first: dict[str, Any]) -> dict[str, Any]:
    """The kernel ran to the end, but not every order of the two sides is proven."""

    deadlock = _stuck(first) or {}
    item = {
        "kind": "lane_order_not_covered",
        "status": "incomplete",
        "message": _LANE_ORDER_MESSAGE,
        # Derived with the order in which the two sides happened to run: not proven.
        "unproven_findings": payload["findings"],
        **{key: deadlock[key] for key in ("blocked_operations", "source_anchor") if key in deadlock},
    }
    payload = {
        **payload,
        "verdict": "incomplete",
        "findings": [],
        "incomplete": [*payload["incomplete"], item],
    }
    payload["coverage"] = {**(payload.get("coverage") or {}), "eligible_for_clean": False}
    return payload


def _is_kernel_error(payload: dict[str, Any]) -> bool:
    """Whether a run that did not reach the end shows something the kernel did wrong."""

    findings = [*payload["findings"], *((payload.get("sync") or {}).get("findings") or ())]
    if any(finding.get("status", "error") == "error" for finding in findings):
        return True
    error = payload["execution_error"]
    return is_kernel_error(error.get("kind"), error.get("error_type"))


def _lane_group_payload(
    checker: NativeChecker, func: Any, options: dict[str, Any]
) -> dict[str, Any]:
    """The payload of one run of the split build, whose limit does not count the build."""

    from .apart import start_cpu_limit
    from .transpiler.suspend_scaffold import lane_groups

    with lane_groups():
        return _run_native_checker(checker, func, **options, after_build=start_cpu_limit).payload


def _run_lane_groups(
    checker: NativeChecker,
    first: NativeCheckerRun,
    func: Any,
    options: dict[str, Any],
    cpu_seconds: float,
) -> NativeCheckerRun:
    """Settle a deadlock that a wait inside a branch may only seem to cause.

    The normal build runs a warp as one task, so such a wait also stops the lanes
    outside the branch. A second build runs both sides in turns, in a process of
    its own. Its result replaces ``first`` when it ran to the end or shows an error
    of the kernel. When it got stuck too, the finding names its waits. However else
    it ends, ``first`` stands, and ``lane_groups`` in the payload and in the details of
    the finding says why. The text of the report does not show it: there a run that was
    made and settled nothing is ``second_run``. ``cpu_seconds``: what ``first`` took.
    """

    def keep(reason: str, error: dict[str, Any] | None = None) -> NativeCheckerRun:
        error = {**(error or deadlock), "lane_groups": reason}
        payload = {**first.payload, "execution_error": error, "lane_groups": reason}
        return replace(first, payload=payload)

    def undecided(outcome: str, said: str | None = None) -> NativeCheckerRun:
        return keep(outcome, {**deadlock, "second_run": said or second_run.text(outcome)})

    from .apart import ApartError, run_apart
    from .transpiler.suspend_scaffold import lane_groups

    deadlock = _stuck(first.payload)
    if first.module is None or deadlock is None:
        return first
    if (deadlock.get("stuck") or {}).get("in_this_order"):
        # In the order the simulator took, no lanes were held back that the split could
        # let run. This saves a run; it does not say that the GPU cannot finish.
        return first
    try:
        with lane_groups():
            if not _has_lane_groups(checker, first.module.source):
                return keep("no branch to split")
    except NumSimError as error:
        return keep(f"{type(error).__name__}: {error}")
    try:
        payload = run_apart(
            f"{__name__}:_lane_group_payload",
            checker,
            func,
            options,
            **second_run.limits(cpu_seconds),
        )
    except ApartError as error:
        return undecided(
            f"the second run has no result: {error}", second_run.without_result(error)
        )
    error = payload["execution_error"]
    if error is not None:
        if error.get("kind") == "deadlock" and not payload["findings"]:
            return keep("the second run ended in deadlock", error)
        if _is_kernel_error(payload):
            return replace(first, payload=payload)
        return undecided(f"the second run ended in {error.get('kind')}")
    if checker == "racecheck" and payload["verdict"] == "incomplete":
        return undecided("the second run is incomplete")
    if checker == "synccheck" and payload["verdict"] != "clean":
        # Synccheck may miss only the proof for the other orders of the two sides.
        payload = _lane_order_incomplete_payload(payload, first.payload)
    return replace(first, payload=payload)


def run_native_checker(
    checker: NativeChecker,
    func: Any,
    *,
    inputs: dict[str, Any] | None,
    coverage_bounds: Any | None = None,
    resource_limits: Any | None = None,
    subset: Any | None = None,
    cache_dir: Any | None = None,
    max_workers: int | Literal["auto"] = 8,
    max_polls: int | None = None,
    max_transitions: int | None = None,
    native_loop_iteration_budget: int = 1_000_000,
    native_loop_reschedule_quantum: int = 64,
) -> NativeCheckerRun:
    """Transpile and run one native checker.

    A deadlock that lanes outside the waiting branch could resolve is run a second
    time with the two sides of that branch in turns; there is no other fallback.
    """

    options = {
        "inputs": inputs,
        "coverage_bounds": coverage_bounds,
        "resource_limits": resource_limits,
        "subset": subset,
        "cache_dir": cache_dir,
        "max_workers": max_workers,
        "max_polls": max_polls,
        "max_transitions": max_transitions,
        "native_loop_iteration_budget": native_loop_iteration_budget,
        "native_loop_reschedule_quantum": native_loop_reschedule_quantum,
    }
    began = time.process_time()

    def start() -> None:
        nonlocal began
        began = time.process_time()

    first = _run_native_checker(checker, func, **options, after_build=start)
    return _run_lane_groups(checker, first, func, options, time.process_time() - began)


__all__ = [
    "NativeBindingPreparation",
    "NativeCheckerRun",
    "default_coverage_bounds",
    "default_resource_limits",
    "native_binding_incomplete_payload",
    "native_evidence_metadata",
    "prepare_native_bindings",
    "run_native_checker",
    "transpile_native_checker_artifact",
]
