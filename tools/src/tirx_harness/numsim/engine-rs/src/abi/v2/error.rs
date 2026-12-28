//! Opaque v2 error transport.

use std::fmt;

/// Engine failure returned by v2 calls.
///
/// The payload is intentionally opaque: adding a checker diagnostic or an
/// engine-internal error kind does not expand the generated-artifact ABI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineError(crate::EngineError);

impl EngineError {
    pub(crate) fn message(message: impl Into<String>) -> Self {
        Self(crate::EngineError::message(message))
    }

    pub(crate) fn refused(error_type: crate::ErrorType, details: impl Into<String>) -> Self {
        Self(crate::EngineError::refused(error_type, details))
    }
}

impl From<crate::EngineError> for EngineError {
    fn from(error: crate::EngineError) -> Self {
        Self(error)
    }
}

impl From<EngineError> for crate::EngineError {
    fn from(error: EngineError) -> Self {
        error.0
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for EngineError {}

/// Whether the report of `error` still needs the instruction that raised it:
/// not if the error names an operation or reports a gap in analysis coverage.
fn needs_location(error: &crate::EngineError) -> bool {
    error.operation_context().is_none()
        && error.synchronization_operations().is_empty()
        && !matches!(
            crate::executor::engine_error_kind(error),
            "analysis_incomplete" | "poll_limit" | "native_loop_iteration_limit"
        )
}

/// Name the instruction at `site` on an error it raised before opening its
/// operation, so the report carries that instruction's kernel line. The kind
/// and message are unchanged.
///
/// Every public instruction does this where its error leaves the engine: the
/// `*_instruction!` macros and `located_instructions!` contain the call.
#[cold]
#[inline(never)]
pub(crate) fn locate_instruction_error<M: crate::engine_mode::EngineMode>(
    engine: &crate::kernel_engine::WarpEngine<M>,
    context: super::ExecCtx,
    site: super::SiteId,
    error: EngineError,
) -> EngineError {
    let error = error.0;
    if !needs_location(&error) {
        return EngineError(error);
    }
    let operation = engine.located_operation_context(
        context.into_inner(),
        site.get(),
        crate::OperationKind::Control,
    );
    EngineError(error.with_located_operation(&operation))
}

/// [`locate_instruction_error`] for a step that has no engine at hand: a
/// register instruction, or generated code between two instructions. The
/// operation then has no loop iterations and no number of its own.
#[cold]
#[inline(never)]
pub(crate) fn locate_step_error(
    context: super::ExecCtx,
    site: super::SiteId,
    error: EngineError,
) -> EngineError {
    let error = error.0;
    if !needs_location(&error) {
        return EngineError(error);
    }
    let context = context.into_inner();
    let operation = crate::OperationContext::new(
        crate::DynamicOpId::new_shared(
            context.kernel_index(),
            context.global_warp_id(),
            0,
            crate::StaticOpId::new(site.get()),
            std::sync::Arc::from([]),
        ),
        crate::OperationKind::Control,
        context.active_mask(),
    )
    .with_control_provenance(context.control_provenance());
    EngineError(error.with_located_operation(&operation))
}
