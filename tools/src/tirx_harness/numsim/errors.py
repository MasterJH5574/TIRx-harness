"""NumSim exception hierarchy."""

from __future__ import annotations

from typing import Any


class NumSimError(RuntimeError):
    """Base class for NumSim failures."""


class UnsupportedTIRxError(NumSimError):
    """Raised when fail-closed transpilation finds unsupported TIRx behavior."""

    def __init__(
        self,
        message: str,
        *,
        unsupported: tuple[str, ...] = (),
        source_span: Any = None,
    ) -> None:
        super().__init__(message)
        self.unsupported = unsupported
        # Span of the node that made the kernel unsupported, when the raiser
        # knows it. Reporting uses this directly, so no whole-function anchor
        # has to be reconstructed for a finding that is really about one node.
        self.source_span = source_span


class MisalignedViewError(UnsupportedTIRxError):
    """Raised for a tensor declared at a byte offset its elements cannot be accessed at.

    NumSim does not simulate the kernel, but the reason is the kernel's: the GPU
    faults on an access to an element that is not naturally aligned.
    """


class UnmodeledTIRxFormError(UnsupportedTIRxError):
    """Raised for a valid public TIRx form NumSim intentionally does not model."""

    def __init__(self, target_id: str, message: str) -> None:
        if not target_id.startswith(("call:", "tile:")):
            raise ValueError(f"invalid NumSim form target {target_id!r}")
        super().__init__(message)
        self.target_id = target_id


class NumSimBuildError(NumSimError):
    """Raised when generated Rust cannot be built or loaded."""


class NumSimExecutionError(NumSimError):
    """Raised when a compiled NumSim artifact fails during execution.

    ``finding`` has the shape of a checker's finding (kind, message, details with
    the operation and its source, and the operand and memory cells), or is None
    when the engine named none of them.
    """

    def __init__(self, message: str, *, finding: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.finding = finding

    @property
    def kind(self) -> str | None:
        """The engine's name of the failure, or None when the engine reported none."""

        return None if self.finding is None else self.finding["kind"]

    @property
    def error_type(self) -> str | None:
        """The engine's ``ErrorType`` of the failure, or None when it has none."""

        return None if self.finding is None else self.finding["details"].get("error_type")


# The engine errors that show something the kernel itself did wrong, by the names of
# ``engine_error_kind`` in executor.rs. Every other kind can also come from the
# simulator or from one of its limits, so it proves nothing about the kernel. Of
# ``oob`` and ``engine_error`` the type decides, see ``_KERNEL_ERROR_TYPES``.
# tests/numsim/registry/test_error_kinds.py asks for a decision about each new kind.
_KERNEL_ERRORS = frozenset(
    {
        "cluster_barrier_duplicate_wait",
        "cluster_barrier_early_arrival",
        "cluster_barrier_partial_warp",
        "cluster_barrier_rearrival_without_wait",
        "cluster_barrier_wait_before_arrival",
        "mbarrier_arrival_overflow",
        "mbarrier_duplicate_arrival_target",
        "mbarrier_invalid_expected_arrivals",
        "mbarrier_invalid_phase",
        "mbarrier_invalid_state_token",
        "mbarrier_local_arrive_remote_address",
        "mbarrier_reinit_before_consumption",
        "mbarrier_reinit_while_active",
        "mbarrier_reinit_without_inval",
        "mbarrier_use_before_init",
        "ptx_contract_violation",
        "register_oversubscription",
        "setmaxnreg_incomplete_warpgroup",
        "setmaxnreg_invalid_count",
        "setmaxnreg_invalid_direction",
        "setmaxnreg_missing_warpgroup_sync",
        "setmaxnreg_partial_warp_participation",
        "tcgen_alloc_after_relinquish",
        "tcgen_allocation_size_increase",
        "tcgen_allocation_unavailable",
        "tcgen_collective_argument_mismatch",
        "tcgen_cta_group_mismatch",
        "tcgen_deallocation_mismatch",
        "tcgen_invalid_columns",
        "tcgen_invalid_cta_group",
        "tcgen_live_allocations_at_exit",
        "tcgen_missing_peer_cta",
        "tcgen_partial_warp_participation",
        "tma_shared_address_misaligned",
        "tmem_access_invalid_target",
        "tmem_access_out_of_bounds",
        "tmem_access_outside_live_allocation",
        "tmem_access_range_overflow",
    }
)


# The types (``ErrorType`` in executor.rs) of an ``oob`` or ``engine_error`` that show
# something the kernel itself did wrong. The others only show that an access left
# what the simulator models, or break a rule that no GPU test has confirmed.
_KERNEL_ERROR_TYPES = frozenset(
    {
        "endless_loop",
        "invalid_descriptor",
        "misaligned_load",
        "misaligned_store",
        "null_address",
        "outside_array",
        "outside_memory",
        "outside_shared_memory",
    }
)


def is_kernel_error(kind: str | None, error_type: str | None = None) -> bool:
    """Whether an execution error of this kind and type is certainly the kernel's."""

    if kind in ("oob", "engine_error"):
        return error_type in _KERNEL_ERROR_TYPES
    return kind in _KERNEL_ERRORS


class InvalidLaunchError(NumSimExecutionError):
    """Raised for a kernel launch CUDA provably rejects on the target architecture.

    The launch never runs, so there is nothing to simulate; ``source_span`` is
    the ``T.device_entry`` launch region whose configuration is invalid.
    """

    def __init__(self, message: str, *, source_span: Any = None) -> None:
        super().__init__(message)
        self.source_span = source_span
