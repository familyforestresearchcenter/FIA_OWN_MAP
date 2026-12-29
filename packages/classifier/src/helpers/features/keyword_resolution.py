from __future__ import annotations

from dataclasses import dataclass

from ..keywords.keyword_resources import ClassificationKeywordResources
from ..keywords.search_result import OwnershipKeywordSearchResult
from ..text_cleaning.ownership_cleaning import OwnershipRegexCleaner
from .agency_hints import build_no_match_hint_texts, has_port_authority_pattern
from .state_reference_resources import StateReferenceResources, StateReferenceSignal


@dataclass(frozen=True, slots=True)
class KeywordSearchResolution:
    result: OwnershipKeywordSearchResult
    keyword_search_text: str
    cleaned_no_keyword_match: bool
    raw_no_keyword_match: bool
    used_raw_fallback: bool
    used_state_reference_hint: bool
    state_signal: StateReferenceSignal


def resolve_keyword_search(
    *,
    cleaned_owner: str,
    owner1_value: str,
    owner2_value: str,
    keyword_resources: ClassificationKeywordResources,
    cleaner: OwnershipRegexCleaner,
    state_reference_resources: StateReferenceResources,
) -> KeywordSearchResolution:
    cleaned_result = OwnershipKeywordSearchResult(
        cleaned_owner=cleaned_owner,
        keyword_resources=keyword_resources,
    )
    raw_keyword_text = cleaner.normalize_original_owner_text(owner1_value, owner2_value)
    raw_result = OwnershipKeywordSearchResult(
        cleaned_owner=raw_keyword_text,
        keyword_resources=keyword_resources,
    )
    state_signal = _select_state_signal(
        state_reference_resources.analyze(cleaned_owner),
        state_reference_resources.analyze(raw_keyword_text),
    )

    cleaned_no_keyword_match = cleaned_result.no_keyword_match
    raw_no_keyword_match = raw_result.no_keyword_match
    used_raw_fallback = False
    base_result = cleaned_result
    base_search_text = cleaned_owner

    if cleaned_result.no_keyword_match and not raw_result.no_keyword_match:
        base_result = raw_result
        base_search_text = raw_keyword_text
        used_raw_fallback = True

    if state_signal.contains_state_government_context and not base_result.contains_state_government:
        state_hint_text = f"{state_signal.source_text} STATE OF".strip()
        state_result = OwnershipKeywordSearchResult(
            cleaned_owner=state_hint_text,
            keyword_resources=keyword_resources,
        )
        if state_result.contains_state_government:
            return KeywordSearchResolution(
                result=state_result,
                keyword_search_text=state_hint_text,
                cleaned_no_keyword_match=cleaned_no_keyword_match,
                raw_no_keyword_match=raw_no_keyword_match,
                used_raw_fallback=used_raw_fallback,
                used_state_reference_hint=True,
                state_signal=state_signal,
            )

    if has_port_authority_pattern(raw_keyword_text) and not base_result.contains_state_government:
        port_hint_text = f"{raw_keyword_text} PORT AUTHORITY STATE OF".strip()
        port_result = OwnershipKeywordSearchResult(
            cleaned_owner=port_hint_text,
            keyword_resources=keyword_resources,
        )
        if port_result.contains_state_government:
            return KeywordSearchResolution(
                result=port_result,
                keyword_search_text=port_hint_text,
                cleaned_no_keyword_match=cleaned_no_keyword_match,
                raw_no_keyword_match=raw_no_keyword_match,
                used_raw_fallback=used_raw_fallback,
                used_state_reference_hint=False,
                state_signal=state_signal,
            )

    if base_result.no_keyword_match:
        for hint_text in build_no_match_hint_texts(owner1_value, owner2_value, raw_keyword_text):
            hint_result = OwnershipKeywordSearchResult(
                cleaned_owner=hint_text,
                keyword_resources=keyword_resources,
            )
            if not hint_result.no_keyword_match:
                return KeywordSearchResolution(
                    result=hint_result,
                    keyword_search_text=hint_text,
                    cleaned_no_keyword_match=cleaned_no_keyword_match,
                    raw_no_keyword_match=raw_no_keyword_match,
                    used_raw_fallback=used_raw_fallback,
                    used_state_reference_hint=False,
                    state_signal=state_signal,
                )

    return KeywordSearchResolution(
        result=base_result,
        keyword_search_text=base_search_text,
        cleaned_no_keyword_match=cleaned_no_keyword_match,
        raw_no_keyword_match=raw_no_keyword_match,
        used_raw_fallback=used_raw_fallback,
        used_state_reference_hint=False,
        state_signal=state_signal,
    )


def _select_state_signal(
    cleaned_signal: StateReferenceSignal,
    raw_signal: StateReferenceSignal,
) -> StateReferenceSignal:
    cleaned_rank = _state_signal_rank(cleaned_signal)
    raw_rank = _state_signal_rank(raw_signal)
    if raw_rank > cleaned_rank:
        return raw_signal
    return cleaned_signal


def _state_signal_rank(signal: StateReferenceSignal) -> tuple[int, int, int, int, int]:
    return (
        int(signal.contains_state_government_context),
        int(signal.exact_state_name_only),
        int(signal.contains_state_reference),
        int(signal.contains_state_abbreviation),
        int(signal.contains_state_full_name),
    )
