from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from ..resources.model_assets import ClassificationModelAssets
from ..schemas.results import ClassificationFeatureResult, LinearModelInferenceResult, ModelScore


@dataclass(slots=True)
class LinearClassifierInference:
    def score(
        self,
        features: ClassificationFeatureResult,
        model_assets: ClassificationModelAssets,
    ) -> LinearModelInferenceResult:
        if not model_assets.can_score():
            return LinearModelInferenceResult(
                available=False,
                top_label=None,
                scores=tuple(),
                reason="model_bundle_not_loaded",
            )

        feature_vector = model_assets.aligned_feature_vector(features.feature_values)
        logits: list[float] = []
        for class_weights, intercept in zip(
            model_assets.class_coefficients,
            model_assets.class_intercepts,
            strict=False,
        ):
            logit = intercept
            for weight, value in zip(class_weights, feature_vector, strict=False):
                logit += weight * value
            logits.append(logit)
        probabilities = self._softmax(logits)
        ordered_scores: list[ModelScore] = []
        for label, probability in zip(model_assets.class_order, probabilities, strict=False):
            ordered_scores.append(ModelScore(label=label, score=probability))
        ordered_scores.sort(key=lambda score: score.score, reverse=True)
        top_label = ordered_scores[0].label if ordered_scores else None
        return LinearModelInferenceResult(
            available=True,
            top_label=top_label,
            scores=tuple(ordered_scores),
            reason=model_assets.model_name or "logistic_regression",
        )

    @staticmethod
    def _softmax(logits: Sequence[float]) -> tuple[float, ...]:
        if not logits:
            return tuple()
        max_logit = max(logits)
        exponentials = [math.exp(logit - max_logit) for logit in logits]
        total = sum(exponentials)
        if total == 0:
            return tuple(0.0 for _ in logits)
        return tuple(value / total for value in exponentials)
