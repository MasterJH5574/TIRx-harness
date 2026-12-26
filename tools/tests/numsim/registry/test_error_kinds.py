"""Every error the engine can raise is the kernel's or possibly the simulator's.

A second run of a kernel that got stuck may replace the first result only with an
error that is certainly the kernel's (``is_kernel_error``).
"""

from __future__ import annotations

import re
from pathlib import Path

from tirx_harness import numsim
from tirx_harness.numsim.errors import _KERNEL_ERROR_TYPES, _KERNEL_ERRORS, is_kernel_error

ENGINE = Path(numsim.__file__).parent / "engine-rs" / "src"

# Limits, gaps and failures of the simulator, waits it may stop at alone, and names
# that hold both kinds of errors. Of ``oob`` and ``engine_error`` the type decides.
SIMULATOR_ERRORS = {
    "address_space_error",
    "analysis_incomplete",
    "async_group_issuer_violation",
    "cluster_barrier_context_mismatch",
    "cluster_barrier_generation_overflow",
    "completion_source_not_quiescent",
    "completion_source_operation_failed",
    "deadlock",
    "duplicate_warp_id",
    "engine_error",
    "memory_error",
    "native_loop_iteration_limit",
    "oob",
    "poll_limit",
    "setmaxnreg_context_mismatch",
    "setmaxnreg_divergence",
    "setmaxnreg_pool_deadlock",
    "setmaxnreg_sequence_mismatch",
    "setmaxnreg_sequence_overflow",
    "synchronization_collective_publication",
    "synchronization_contract_mismatch",
    "synchronization_duplicate_arrival",
    "synchronization_duplicate_contribution",
    "synchronization_duplicate_waiter",
    "synchronization_empty_participant_set",
    "synchronization_invalid_warpgroup_width",
    "synchronization_key_scope_mismatch",
    "synchronization_not_a_participant",
    "synchronization_phase_already_armed",
    "synchronization_phase_already_complete",
    "synchronization_phase_not_armed",
    "synchronization_phase_out_of_order",
    "synchronization_transaction_overflow",
    "synchronization_undefined_occurrence",
    "tcgen_lifecycle_state_missing",
    "tmem_access_lifecycle_state_missing",
    "warp_collective_divergence",
    "warp_outside_topology",
    "warp_panicked",
    "worker_failed",
}

# Types that do not prove an error of the kernel: the access left something only the
# simulator declares, or no GPU test shows that breaking the rule fails.
UNPROVEN_TYPES = {
    "address_overflow",
    "misaligned_atomic",
    "misaligned_barrier",
    "misaligned_cache_range",
    "misaligned_copy",
    "misaligned_descriptor",
    "misaligned_matrix_row",
    "misaligned_tensor_map",
    "misaligned_tma",
    "misaligned_tma_box",
    "misaligned_tmem",
    "misaligned_view",
    "outside_cluster",
    "outside_declared_range",
    "outside_declared_views",
    "outside_tensor_map",
    "outside_tmem",
    "outside_tmem_region",
    "scale_copies_differ",
    "tmem_not_allocated",
}

# Where ``engine_error_kind`` takes the name from another enum.
NAMED_ELSEWHERE = {
    "Setmaxnreg": ("setmaxnreg.rs", "SetmaxnregErrorKind"),
    "TcgenLifecycle": ("tcgen.rs", "TcgenLifecycleErrorKind"),
    "TmemAccess": ("tcgen.rs", "TmemAccessErrorKind"),
}


def _block(file: str, start: str) -> str:
    """The item of a formatted Rust file that begins with ``start``."""

    source = (ENGINE / file).read_text(encoding="utf-8")
    assert source.count(start) == 1, start
    return source.split(start)[1].split("\n}\n")[0]


def _names(block: str) -> set[str]:
    return set(re.findall(r'"([a-z0-9_]+)"', block))


def test_every_error_kind_of_the_engine_is_classified() -> None:
    blocks = [
        _block("executor.rs", f"fn {name}(error: ")
        for name in ("engine_error_kind", "synchronization_error_kind")
    ]
    delegated = re.findall(r"(\w+)\(source\) => source\.kind\(\)", "".join(blocks))
    assert sorted(delegated) == sorted(NAMED_ELSEWHERE)
    blocks += [_block(file, f"impl {enum} {{") for file, enum in NAMED_ELSEWHERE.values()]
    raised = set().union(*map(_names, blocks))
    assert len(raised) > 70

    assert SIMULATOR_ERRORS.isdisjoint(_KERNEL_ERRORS)
    unclassified = raised - SIMULATOR_ERRORS - _KERNEL_ERRORS
    assert not unclassified, f"add to errors._KERNEL_ERRORS or to SIMULATOR_ERRORS: {unclassified}"
    assert SIMULATOR_ERRORS | _KERNEL_ERRORS == raised


def test_every_error_type_of_the_engine_is_classified() -> None:
    types = _names(_block("executor.rs", "\nerror_types! {"))
    assert UNPROVEN_TYPES.isdisjoint(_KERNEL_ERROR_TYPES)
    assert UNPROVEN_TYPES | _KERNEL_ERROR_TYPES == types


def test_an_unknown_error_is_not_called_the_kernels() -> None:
    assert is_kernel_error("mbarrier_use_before_init")
    for kind in (None, "deadlock", "a_new_error"):
        assert not is_kernel_error(kind)
    for kind in ("oob", "engine_error"):
        assert is_kernel_error(kind, "outside_memory")
        for error_type in (None, "outside_declared_views", "a_new_type"):
            assert not is_kernel_error(kind, error_type)
