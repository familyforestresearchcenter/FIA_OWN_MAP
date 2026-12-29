from __future__ import annotations

from dataclasses import dataclass
from ...schemas.keyword_search_audit import KeywordSearchAudit
from ..keywords.search_result import OwnershipKeywordSearchResult
from ...schemas.io import ClassificationRow
from ...schemas.results import ClassificationFeatureResult
from ..text_cleaning.normalization import NormalizedOwnershipRow
from ..text_cleaning.ownership_cleaning import OwnershipRegexCleaner, default_ownership_regex_cleaner
from .keyword_resolution import resolve_keyword_search
from .state_reference_resources import StateReferenceResources, default_state_reference_resources
from .structure_signals import OwnershipStructureSignals


@dataclass(slots=True)
class ClassificationFeatureBuilder:
    cleaner: OwnershipRegexCleaner
    state_reference_resources: StateReferenceResources

    def __init__(
        self,
        cleaner: OwnershipRegexCleaner | None = None,
        state_reference_resources: StateReferenceResources | None = None,
    ) -> None:
        self.cleaner = cleaner or default_ownership_regex_cleaner()
        self.state_reference_resources = state_reference_resources or default_state_reference_resources()

    def _resolve(self, row: ClassificationRow, normalized: NormalizedOwnershipRow, keyword_resources):
        return resolve_keyword_search(
            cleaned_owner=normalized.combined_text,
            owner1_value=row.owner1,
            owner2_value=row.owner2 or "",
            keyword_resources=keyword_resources,
            cleaner=self.cleaner,
            state_reference_resources=self.state_reference_resources,
        )

    def audit_keywords(
        self,
        row: ClassificationRow,
        normalized: NormalizedOwnershipRow,
        keyword_resources,
    ) -> KeywordSearchAudit:
        """Debug-only: every keyword hit behind the features, over the text that actually matched."""
        resolution = self._resolve(row, normalized, keyword_resources)
        return OwnershipKeywordSearchResult(
            cleaned_owner=resolution.keyword_search_text,
            keyword_resources=keyword_resources,
            debug=True,
        ).audit

    def build(
        self,
        row: ClassificationRow,
        normalized: NormalizedOwnershipRow,
        keyword_resources,
    ) -> ClassificationFeatureResult:
        feature_values: dict[str, object] = {
            "has_owner2": bool(normalized.owner2),
            "has_digits": any(char.isdigit() for char in normalized.combined_text),
            "has_state": bool((row.state or "").strip()),
        }

        resolution = self._resolve(row, normalized, keyword_resources)

        structure_signals = OwnershipStructureSignals(owner1=row.owner1, owner2=row.owner2 or "")
        matched_groups = {
            group_name: keyword_resources.matched_group_terms(group_name, resolution.keyword_search_text)
            for group_name in keyword_resources.groups
        }

        feature_values.update(structure_signals.to_feature_dict())
        feature_values.update(resolution.result.to_feature_dict())
        feature_values.update(resolution.state_signal.to_feature_dict())

        for group_name in keyword_resources.groups:
            matched_terms = matched_groups[group_name]
            feature_values[f"kw_{group_name}"] = bool(matched_terms)

        return ClassificationFeatureResult(
            feature_values=feature_values,
            matched_groups=matched_groups,
        )
