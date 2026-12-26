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

/// Name the instruction at `site` on an error it raised before opening its
/// operation, so the report carries that instruction's kernel line. The kind
/// and message are unchanged, and an error that already names an operation,
/// or reports a gap in analysis coverage, passes through as it is.
#[cold]
#[inline(never)]
pub(crate) fn locate_instruction_error(
    engine: &super::Engine,
    context: super::ExecCtx,
    site: super::SiteId,
    error: EngineError,
) -> EngineError {
    let error = error.0;
    if error.operation_context().is_some()
        || matches!(
            crate::executor::engine_error_kind(&error),
            "analysis_incomplete" | "poll_limit" | "native_loop_iteration_limit"
        )
    {
        return EngineError(error);
    }
    let operation = engine.located_operation_context(
        context.into_inner(),
        site.get(),
        crate::OperationKind::Control,
    );
    EngineError(error.with_located_operation(&operation))
}
