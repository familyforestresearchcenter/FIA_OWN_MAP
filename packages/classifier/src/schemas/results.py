from __future__ import annotations

from dataclasses import dataclass, field

from .io import ClassificationRow


@dataclass(frozen=True, slots=True)
class TraceEvent:
    stage: str
    message: str
    details: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HardGateResult:
    assigned_class: int | None = None
    reason: str | None = None
    locked: bool = False


@dataclass(frozen=True, slots=True)
class ClassificationFeatureResult:
    # Retained results keep only truthy values; absent keys mean false/zero. feature_count is the unpruned size.
    feature_values: dict[str, bool] = field(default_factory=dict)
    matched_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    feature_count: int = 0


@dataclass(frozen=True, slots=True)
class ModelScore:
    label: int
    score: float


@dataclass(frozen=True, slots=True)
class LinearModelInferenceResult:
    available: bool
    top_label: int | None
    scores: tuple[ModelScore, ...] = ()
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ClassificationReconciliationResult:
    final_class: int | None
    source: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    row: ClassificationRow
    normalized: str
    hard_gate: HardGateResult
    features: ClassificationFeatureResult
    model: LinearModelInferenceResult
    reconciliation: ClassificationReconciliationResult

    @property
    def trace(self) -> tuple[TraceEvent, ...]:
        """Decision trace rebuilt on demand from stored fields so it is never retained per row.

        Carries codes, counts and scores only; owner text is PII and must not appear in trace details.
        """
        events = [TraceEvent("normalization", "Normalized owner names.", {"has_text": bool(self.normalized)})]
        if self.hard_gate.locked:
            events += [
                TraceEvent("hard_gate", "Applied explicit hard gate.", {"reason": self.hard_gate.reason}),
                TraceEvent("features", "Skipped feature generation because hard gate locked."),
                TraceEvent("inference", "Skipped model inference because hard gate locked.", {"available": False}),
            ]
        else:
            events += [
                TraceEvent("hard_gate", "No hard gate fired."),
                TraceEvent("features", "Built keyword and context features.", {"feature_count": self.features.feature_count}),
                TraceEvent(
                    "inference",
                    "Model inference step completed.",
                    {
                        "available": self.model.available,
                        "top_label": self.model.top_label,
                        "top_scores": [[score.label, round(score.score, 4)] for score in self.model.scores[:3]],
                    },
                ),
            ]
        events.append(
            TraceEvent(
                "reconcile",
                "Resolved final class.",
                {"final_class": self.reconciliation.final_class, "source": self.reconciliation.source},
            )
        )
        return tuple(events)

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.row.source_id,
            "owner1": self.row.owner1,
            "owner2": self.row.owner2,
            "state": self.row.state,
            "county": self.row.county,
            "final_class": self.reconciliation.final_class,
            "decision_source": self.reconciliation.source,
            "decision_reason": self.reconciliation.reason,
            "validation_errors": "",
        }


@dataclass(frozen=True, slots=True)
class ClassificationBatchResult:
    results: tuple[ClassificationResult, ...]
    class_counts: dict[int | None, int] = field(default_factory=dict)
    used_parallelism: bool = False
    worker_count: int = 1
    chunk_size: int = 0

    @classmethod
    def from_results(
        cls,
        results: tuple[ClassificationResult, ...],
        *,
        used_parallelism: bool = False,
        worker_count: int = 1,
        chunk_size: int = 0,
    ) -> "ClassificationBatchResult":
        class_counts: dict[int | None, int] = {}
        for result in results:
            label = result.reconciliation.final_class
            class_counts[label] = class_counts.get(label, 0) + 1
        return cls(
            results=results,
            class_counts=class_counts,
            used_parallelism=used_parallelism,
            worker_count=worker_count,
            chunk_size=chunk_size,
        )
