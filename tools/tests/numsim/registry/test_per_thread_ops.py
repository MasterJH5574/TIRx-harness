"""Which operations one thread executes for itself (PTX ISA 9.5, 3.2 and 9.7).

The lane groups of a warp may run such an operation at different times. PTX spells
what the threads of a warp run together with ``.sync`` or ``.aligned``.
"""

from __future__ import annotations

from tirx_harness.numsim.transpiler import native_frontend
from tirx_harness.numsim.transpiler.ptx_dialect import PTX_SCHEMA_BY_OP_NAME, ptx_collectives

ROWS = {row["ir_name"]: row for row in native_frontend.registry_ops()}
PER_THREAD = {name for name, row in ROWS.items() if row["per_thread"]}


def test_the_table_decides_for_ptx_operations() -> None:
    apart = {
        name for name in PTX_SCHEMA_BY_OP_NAME if ROWS[name]["support"] != "rejected"
    } - ptx_collectives()
    # Per thread in PTX, but not in the model; schema.rs gives the reasons.
    not_modeled = apart - PER_THREAD
    assert not_modeled == {"tirx.ptx.activemask"} | {
        name
        for name in PTX_SCHEMA_BY_OP_NAME
        if name.startswith("tirx.ptx.cp_async_") and not name.startswith("tirx.ptx.cp_async_bulk")
    }
    assert PER_THREAD.isdisjoint(ptx_collectives())


def test_known_operations_are_on_the_right_side() -> None:
    ptx = "tirx.ptx."
    for name in (
        "mbarrier_arrive_nocount",
        "cp_async_bulk_commit_group",
        "cp_async_bulk_wait_group",
        "cp_async_bulk_g2s_cta",
        "fence_proxy",
        "fence_alias_sync_restrict_read",
        "fence_proxy_tensormap_acquire",
        "fence_proxy_tensormap_release",
        "tcgen05_commit",
        "tcgen05_commit_sync_restrict",
        "tcgen05_mma_ss",
    ):
        assert ptx + name in PER_THREAD, name
    assert {"tirx.cuda.nano_sleep", "tirx.cuda.printf", "tirx.cuda.mbarrier_wait"} <= PER_THREAD
    for name in (
        "bar_sync",
        "barrier_arrive",
        "barrier_cluster_arrive",
        "barrier_cluster_wait",
        "elect_sync",
        "ldmatrix",
        "mma",
        "redux_sync",
        "shfl_sync",
        "stmatrix",
        "tcgen05_alloc",
        "tcgen05_ld",
        "tcgen05_wait",
        "tensormap_cp_fenceproxy",
        "vote_sync",
    ):
        assert ptx + name in ptx_collectives(), name


def test_a_helper_named_after_a_collective_is_one() -> None:
    """A new helper of this kind has to be added to the list in schema.rs."""

    words = ("sync", "shfl", "shuffle", "reduce", "ballot", "mask", "mma_", "ldmatrix", "matrix")
    helpers = PER_THREAD - set(PTX_SCHEMA_BY_OP_NAME)
    named = {name for name in helpers if any(word in name for word in words)}
    # Computes the bits of a descriptor.
    assert named == {"tirx.cuda.tcgen05_encode_matrix_descriptor"}
