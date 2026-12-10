from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

from ownership_shared import join_parts, normalize_whitespace

from ..resources.name_cleaning_resources import NameCleaningResources
from ..resources.normalization_resources import NormalizationResources
from .models.keyword import Keyword


@dataclass(frozen=True, slots=True)
class OwnershipRegexCleaner:
    name_cleaning_resources: NameCleaningResources
    normalization_resources: NormalizationResources

    def clean_ownership_name(self, owner1: str | None, owner2: str | None = None) -> str:
        text = join_parts(normalize_whitespace(owner1), normalize_whitespace(owner2))
        for source, target in self.normalization_resources.replacements.items():
            text = re.sub(source, target, text, flags=re.IGNORECASE)
        for keyword in self._group_keywords("name_cleaner", "biz_word_drop"):
            text = re.sub(_keyword_pattern(keyword), " ", text, flags=re.IGNORECASE)
        text = _collapse_spaced_acronyms(text)
        text = re.sub(r"\b[a-zA-Z]\b", "", text)
        text = unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("utf-8")
        text = re.sub(r"[^A-Za-z0-9 ]+", " ", text)
        return " ".join(text.upper().split())

    def normalize_original_owner_text(
        self,
        owner1: str | None,
        owner2: str | None = None,
    ) -> str:
        text = join_parts(normalize_whitespace(owner1), normalize_whitespace(owner2))
        text = _collapse_spaced_acronyms(text)
        text = unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("utf-8")
        text = re.sub(r"[^A-Za-z0-9]+", " ", text)
        return " ".join(text.upper().split())

    def _group_keywords(self, *group_names: str) -> tuple[Keyword, ...]:
        keywords: list[Keyword] = []
        for group_name in group_names:
            keywords.extend(self.name_cleaning_resources.group(group_name).keywords)
        return tuple(keywords)


@lru_cache(maxsize=1)
def default_ownership_regex_cleaner() -> OwnershipRegexCleaner:
    return OwnershipRegexCleaner(
        name_cleaning_resources=NameCleaningResources.from_default_json(),
        normalization_resources=NormalizationResources.from_default_csv(),
    )


def _keyword_pattern(keyword: Keyword) -> str:
    if keyword.acronym:
        letters = [re.escape(letter) for letter in keyword.value.replace(".", "").replace(" ", "").upper() if letter]
        return r"\b" + r"\s*\.?\s*".join(letters) + r"\b"
    if not keyword.value.strip():
        return r"$^"
    return rf"\b{re.escape(keyword.value)}\b"


def _collapse_spaced_acronyms(text: str) -> str:
    collapsed_parts: list[str] = []
    run: list[str] = []

    for raw_token in text.split():
        letters_only = re.sub(r"[^A-Za-z]", "", raw_token)
        if len(letters_only) == 1 and letters_only.isalpha():
            run.append(letters_only)
            continue

        if run:
            collapsed_parts.append("".join(run) if len(run) > 1 else run[0])
            run.clear()
        collapsed_parts.append(raw_token)

    if run:
        collapsed_parts.append("".join(run) if len(run) > 1 else run[0])

    return " ".join(collapsed_parts)
