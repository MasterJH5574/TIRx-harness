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


class InvalidLaunchError(NumSimExecutionError):
    """Raised for a kernel launch CUDA provably rejects on the target architecture.

    The launch never runs, so there is nothing to simulate; ``source_span`` is
    the ``T.device_entry`` launch region whose configuration is invalid.
    """

    def __init__(self, message: str, *, source_span: Any = None) -> None:
        super().__init__(message)
        self.source_span = source_span
