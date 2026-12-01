//! Canonical Plan decoding and selection of the execution backend for replay.
use super::*;
use std::sync::Arc;

impl ResolvedCommonPlan {
    /// Decode and independently resolve one exact self-contained Plan.
    ///
    /// The caller supplies external linear and adaptive-time providers. Fixed-step
    /// midpoint uses the built-in host implementation. Exact identities and
    /// versions must reproduce the persisted Plan. Exactly one supplied adaptive
    /// provider must match; missing or ambiguous matches are rejected.
    pub fn from_bytes(
        bytes: &[u8],
        linear_backend: &dyn LinearSolverBackend,
        time_backend: &[TimeBackendCapabilities],
    ) -> Result<Self, Diagnostic> {
        WireResolvedCommonPlan::decode(bytes)?.replay(bytes, linear_backend, time_backend)
    }

    /// Decode once and construct the linear backend for the recorded execution request.
    /// Plans without a linear request pass `None` to the factory.
    ///
    /// # Errors
    /// Rejects invalid or noncanonical artifacts, unavailable releases and incompatible backends.
    pub fn from_bytes_with_execution<'a>(
        bytes: &[u8],
        available: &[ExecutionProvider],
        time_backend: &[TimeBackendCapabilities],
        backend_for: impl FnOnce(
            Option<(ExecutionProvider, NonZeroUsize)>,
        ) -> Result<Arc<dyn LinearSolverBackend + 'a>, Diagnostic>,
    ) -> Result<Self, Diagnostic> {
        let wire = WireResolvedCommonPlan::decode(bytes)?;
        let requested = wire
            .solve
            .as_ref()
            .map(|solve| match solve {
                WireSolve::Linear { linear } | WireSolve::Newton { linear, .. } => {
                    linear.execution_request(available)
                }
            })
            .transpose()?;
        let backend = backend_for(requested)?;
        wire.replay(bytes, backend.as_ref(), time_backend)
    }
}

impl WireResolvedCommonPlan {
    fn decode(bytes: &[u8]) -> Result<Self, Diagnostic> {
        if bytes.len() > MAX_BYTES {
            return Err(invalid(format!(
                "resolved common Plan has {} bytes, exceeding the {MAX_BYTES} byte limit",
                bytes.len()
            )));
        }
        let wire: WireResolvedCommonPlan = serde_json::from_slice(bytes)
            .map_err(|error| invalid(format!("invalid resolved common Plan JSON: {error}")))?;
        wire.validate_header()?;
        Ok(wire)
    }

    fn replay(
        &self,
        bytes: &[u8],
        linear_backend: &dyn LinearSolverBackend,
        time_backend: &[TimeBackendCapabilities],
    ) -> Result<ResolvedCommonPlan, Diagnostic> {
        let mut resolved = self.resolve(linear_backend, time_backend)?;
        if let Some(context) = &self.run_planning {
            resolved =
                resolved.for_run(context.steps, context.output_steps.clone(), linear_backend)?;
        }
        if resolved.to_bytes()? != bytes {
            return Err(invalid(
                "resolved common Plan bytes are not the canonical encoding of their content",
            ));
        }
        Ok(resolved)
    }
}
