from __future__ import annotations

from ...schemas.results import (
    ClassificationReconciliationResult,
    HardGateResult,
    LinearModelInferenceResult,
)


def reconcile_classification(
    hard_gate: HardGateResult,
    model_result: LinearModelInferenceResult,
) -> ClassificationReconciliationResult:
    if hard_gate.locked:
        return ClassificationReconciliationResult(
            final_class=hard_gate.assigned_class,
            source="hard_gate",
            reason=hard_gate.reason,
        )
    if model_result.available:
        return ClassificationReconciliationResult(
            final_class=model_result.top_label,
            source="model",
            reason=model_result.reason,
        )
    return ClassificationReconciliationResult(
        final_class=None,
        source="unresolved",
        reason="model_unavailable",
    )

