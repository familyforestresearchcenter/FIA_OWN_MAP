from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import itertools
import re
from typing import Mapping

from metaphone import doublemetaphone

from .known_entity_resources import KnownEntityResources
from .name_expander_resources import NameExpanderResources
from .reduction_models import (
    MetaphoneCodeSet,
    NameReductionPlan,
    NameSeedLookup,
)


@dataclass(frozen=True, slots=True)
class OwnershipNameMatchingHelper:
    name_expander_resources: NameExpanderResources = field(
        default_factory=NameExpanderResources.from_default_json
    )
    known_entity_resources: KnownEntityResources = field(
        default_factory=KnownEntityResources.from_default_json
    )

    def build_metaphone_codes(self, cleaned_owner: str) -> tuple[str, ...]:
        return self.build_metaphone_code_set(cleaned_owner).primary_codes

    def build_metaphone_code_set(self, cleaned_owner: str) -> MetaphoneCodeSet:
        return _metaphone_code_set(cleaned_owner)

    def build_matching_text(
        self,
        *,
        cleaned_owner: str = "",
        owner1: str | None = None,
        owner2: str | None = None,
    ) -> str:
        normalized_cleaned_owner = " ".join(str(cleaned_owner or "").split())
        if normalized_cleaned_owner:
            return normalized_cleaned_owner
        parts: list[str] = []
        owner1_key = self.normalize_raw_owner_key(owner1 or "")
        if owner1_key:
            parts.append(owner1_key)
        owner2_key = self.normalize_raw_owner_key(owner2 or "")
        if owner2_key:
            parts.append(owner2_key)
        return " ".join(parts).strip()

    def normalize_raw_owner_key(self, value: str) -> str:
        return self._normalize_raw_owner_key(value)

    def build_cleaned_owner_key(self, value: str) -> str:
        return self._default_clean_name(value)

    def build_raw_name_index(self, raw_owner_texts: tuple[str, ...]) -> tuple[dict[str, tuple[int, ...]], tuple[int, ...]]:
        grouped_indices: dict[str, list[int]] = {}
        skipped_indices: list[int] = []
        for index, raw_owner_text in enumerate(raw_owner_texts):
            raw_key = self._normalize_raw_owner_key(raw_owner_text)
            if not raw_key:
                skipped_indices.append(index)
                continue
            grouped_indices.setdefault(raw_key, []).append(index)
        raw_name_index: dict[str, tuple[int, ...]] = {}
        for name, indices in grouped_indices.items():
            raw_name_index[name] = tuple(indices)
        return raw_name_index, tuple(skipped_indices)

    def build_cleaned_name_index(self, raw_name_index: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
        grouped_indices: dict[str, list[int]] = {}
        for raw_name, source_indices in raw_name_index.items():
            cleaned_key = self._default_clean_name(raw_name)
            if not cleaned_key:
                continue
            grouped_indices.setdefault(cleaned_key, []).extend(source_indices)
        cleaned_name_index: dict[str, tuple[int, ...]] = {}
        for name, indices in grouped_indices.items():
            cleaned_name_index[name] = tuple(indices)
        return cleaned_name_index

    def build_canonical_name_index(
        self,
        cleaned_names: tuple[str, ...],
        canonical_entity_lookup: Mapping[str, str],
    ) -> dict[str, tuple[str, ...]]:
        grouped_names: dict[str, list[str]] = {}
        for cleaned_name in cleaned_names:
            canonical_key = canonical_entity_lookup.get(cleaned_name, cleaned_name)
            grouped_names.setdefault(canonical_key, []).append(cleaned_name)
        canonical_name_index: dict[str, tuple[str, ...]] = {}
        for name, names in grouped_names.items():
            canonical_name_index[name] = tuple(names)
        return canonical_name_index

    def build_canonical_entity_lookup_for_owncd(
        self,
        owncd: int,
    ) -> dict[str, str]:
        lookup: dict[str, str] = {}
        for definition in self.known_entity_resources.definitions_for_owncd(owncd):
            candidate_terms = (definition.canonical_name, *definition.search_terms)
            for term in candidate_terms:
                cleaned_term = self._default_clean_name(term)
                if cleaned_term:
                    lookup[cleaned_term] = definition.canonical_name
        return lookup

    def build_candidate_metaphone_index(self, unresolved_names: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        grouped_names: dict[str, list[str]] = {}
        for cleaned_name in unresolved_names:
            code_set = self.build_metaphone_code_set(cleaned_name)
            if not code_set.primary_codes:
                continue
            grouped_names.setdefault(code_set.primary_codes[0], []).append(cleaned_name)
        candidate_metaphone_index: dict[str, tuple[str, ...]] = {}
        for code, names in grouped_names.items():
            candidate_metaphone_index[code] = tuple(names)
        return candidate_metaphone_index

    def build_candidate_metaphone_representatives(
        self,
        candidate_metaphone_index: Mapping[str, tuple[str, ...]],
    ) -> dict[str, str]:
        representatives: dict[str, str] = {}
        for code, names in candidate_metaphone_index.items():
            if names:
                representatives[code] = names[0]
        return representatives

    def build_seed_lookup(
        self,
        cleaned_names: tuple[str, ...],
        canonical_entity_lookup: Mapping[str, str],
    ) -> NameSeedLookup:
        canonical_name_index = self.build_canonical_name_index(cleaned_names, canonical_entity_lookup)
        name_to_seed_key: dict[str, str] = {}

        for canonical_name, grouped_names in canonical_name_index.items():
            if canonical_name in canonical_entity_lookup.values():
                for grouped_name in grouped_names:
                    name_to_seed_key[grouped_name] = f"ENTITY:{canonical_name}"

        entity_metaphone_lookup: dict[str, set[str]] = {}
        for cleaned_name, seed_key in name_to_seed_key.items():
            if not seed_key.startswith("ENTITY:"):
                continue
            code_set = self.build_metaphone_code_set(cleaned_name)
            for primary_code in code_set.primary_codes:
                entity_metaphone_lookup.setdefault(primary_code, set()).add(seed_key)

        unresolved_name_list: list[str] = []
        for name in cleaned_names:
            if name not in name_to_seed_key:
                unresolved_name_list.append(name)
        unresolved_names = tuple(unresolved_name_list)
        for cleaned_name in unresolved_names:
            code_set = self.build_metaphone_code_set(cleaned_name)
            matching_entity_seeds: set[str] = set()
            for primary_code in code_set.primary_codes:
                for seed_key in entity_metaphone_lookup.get(primary_code, ()):
                    matching_entity_seeds.add(seed_key)
            if len(matching_entity_seeds) == 1:
                for seed_key in matching_entity_seeds:
                    name_to_seed_key[cleaned_name] = seed_key
                    break

        unresolved_name_list = []
        for name in cleaned_names:
            if name not in name_to_seed_key:
                unresolved_name_list.append(name)
        unresolved_names = tuple(unresolved_name_list)
        for primary_code, grouped_names in self.build_candidate_metaphone_index(unresolved_names).items():
            seed_key = f"MPH:{primary_code}"
            for grouped_name in grouped_names:
                name_to_seed_key[grouped_name] = seed_key

        for cleaned_name in cleaned_names:
            name_to_seed_key.setdefault(cleaned_name, f"NAME:{cleaned_name}")

        seed_key_to_names: dict[str, list[str]] = {}
        metaphone_lookup_index: dict[str, list[str]] = {}
        for cleaned_name in cleaned_names:
            seed_key = name_to_seed_key[cleaned_name]
            seed_key_to_names.setdefault(seed_key, []).append(cleaned_name)
            code_set = self.build_metaphone_code_set(cleaned_name)
            for primary_code in code_set.primary_codes:
                metaphone_lookup_index.setdefault(primary_code, []).append(seed_key)

        frozen_seed_key_to_names: dict[str, tuple[str, ...]] = {}
        for seed_key, grouped_names in seed_key_to_names.items():
            frozen_seed_key_to_names[seed_key] = unique_strings(grouped_names)
        frozen_metaphone_lookup_index: dict[str, tuple[str, ...]] = {}
        for primary_code, seed_keys in metaphone_lookup_index.items():
            frozen_metaphone_lookup_index[primary_code] = unique_strings(seed_keys)

        return NameSeedLookup(
            name_to_seed_key=name_to_seed_key,
            seed_key_to_names=frozen_seed_key_to_names,
            metaphone_lookup_index=frozen_metaphone_lookup_index,
        )

    def build_name_reduction_plan(
        self,
        raw_owner_texts: tuple[str, ...],
        canonical_entity_lookup: Mapping[str, str],
    ) -> NameReductionPlan:
        raw_name_index, skipped_raw_indices = self.build_raw_name_index(raw_owner_texts)
        cleaned_name_index = self.build_cleaned_name_index(raw_name_index)
        cleaned_names = tuple(cleaned_name_index.keys())
        canonical_name_index = self.build_canonical_name_index(cleaned_names, canonical_entity_lookup)
        seed_lookup = self.build_seed_lookup(cleaned_names, canonical_entity_lookup)
        unresolved_name_list: list[str] = []
        for name in cleaned_names:
            if not seed_lookup.name_to_seed_key[name].startswith("ENTITY:"):
                unresolved_name_list.append(name)
        unresolved_names = tuple(unresolved_name_list)
        candidate_metaphone_index = self.build_candidate_metaphone_index(unresolved_names)
        candidate_metaphone_representatives = self.build_candidate_metaphone_representatives(
            candidate_metaphone_index
        )
        return NameReductionPlan(
            raw_name_index=raw_name_index,
            cleaned_name_index=cleaned_name_index,
            canonical_name_index=canonical_name_index,
            candidate_metaphone_index=candidate_metaphone_index,
            candidate_metaphone_representatives=candidate_metaphone_representatives,
            seed_lookup=seed_lookup,
            skipped_raw_indices=skipped_raw_indices,
            unresolved_names=unresolved_names,
            should_run_metaphone=len(unresolved_names) > 1,
        )

    def build_name_reduction_plan_for_owncd(
        self,
        raw_owner_texts: tuple[str, ...],
        owncd: int,
    ) -> NameReductionPlan:
        canonical_entity_lookup = self.build_canonical_entity_lookup_for_owncd(owncd)
        return self.build_name_reduction_plan(
            raw_owner_texts=raw_owner_texts,
            canonical_entity_lookup=canonical_entity_lookup,
        )

    def build_unique_ownership_id(self, cleaned_owner: str, combined_address: str) -> str | None:
        return None

    @staticmethod
    def _normalize_raw_owner_key(value: str) -> str:
        return " ".join(str(value or "").split())

    def _default_clean_name(self, value: str) -> str:
        expanded_value = self.name_expander_resources.expand_text(str(value or ""))
        without_periods = expanded_value.replace(".", "")
        normalized = re.sub(r"[^A-Za-z0-9 ]+", " ", without_periods).upper()
        tokens = [token for token in normalized.split() if not (len(token) == 1 and token.isalpha())]
        return " ".join(tokens)


@lru_cache(maxsize=1)
def default_ownership_name_matching_helper() -> OwnershipNameMatchingHelper:
    return OwnershipNameMatchingHelper()


# Bounded: the same cleaned names recur across addresses, but a full state has millions of distinct names.
@lru_cache(maxsize=20_000)
def _metaphone_code_set(cleaned_owner: str) -> MetaphoneCodeSet:
    primary_codes: list[str] = []
    secondary_codes: list[str] = []

    for parts in _name_combinations(cleaned_owner):
        primary_code, secondary_code = doublemetaphone("".join(sorted(parts)))
        if primary_code:
            primary_codes.append(primary_code)
        if secondary_code:
            secondary_codes.append(secondary_code)

    unique_primary = unique_strings(primary_codes)
    unique_secondary = unique_strings(secondary_codes)
    all_codes: list[str] = []
    all_codes.extend(unique_primary)
    all_codes.extend(unique_secondary)
    unique_all = unique_strings(all_codes)
    return MetaphoneCodeSet(
        cleaned_owner=cleaned_owner,
        primary_codes=unique_primary,
        secondary_codes=unique_secondary,
        all_codes=unique_all,
    )


def _name_combinations(cleaned_owner: str) -> tuple[tuple[str, ...], ...]:
    token_list: list[str] = []
    for token in cleaned_owner.split():
        if token:
            token_list.append(token)
    tokens = tuple(token_list)
    if not tokens:
        return tuple()

    combinations: list[tuple[str, ...]] = [tokens]
    if len(tokens) > 2:
        for parts in itertools.combinations(tokens, len(tokens) - 1):
            combinations.append(tuple(parts))
    return tuple(combinations)


def unique_strings(values) -> tuple[str, ...]:
    seen: set[str] = set()
    unique_values: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique_values.append(value)
    return tuple(unique_values)
