from __future__ import annotations

from importlib.resources import files
import json
from pathlib import Path
from typing import Mapping

from ...schemas.canonical_keyword import CanonicalKeyword
from ...schemas.keyword import Keyword
from ...schemas.keyword_group import KeywordGroup
from ...schemas.keyword_validation import validate_definition


def default_keywords_path() -> Path:
    return Path(files("classifier.src").joinpath("resources", "default_keywords.json"))


def load_keyword_json(path: str | Path) -> tuple[dict[str, KeywordGroup], dict[str, CanonicalKeyword]]:
    """Parse a keyword JSON file into (groups, canonical definitions); raise ValueError on malformed entries."""
    source_path = Path(path)
    payload = json.loads(_strip_json_line_comments(source_path.read_text(encoding="utf-8-sig")))

    if not isinstance(payload, dict):
        raise ValueError(f"Keyword JSON at {source_path} must be a dictionary of canonical names.")

    group_keywords: dict[str, list[Keyword]] = {}
    definitions: dict[str, CanonicalKeyword] = {}

    for canonical_name, raw_definition in payload.items():
        if not isinstance(raw_definition, dict):
            raise ValueError(f"Keyword definition for {canonical_name!r} must be an object.")

        group_name = str(raw_definition.get("keyword_group") or "").strip()
        if not group_name:
            raise ValueError(f"Keyword definition for {canonical_name!r} is missing keyword_group.")
        if "OWNCD" not in raw_definition:
            raise ValueError(f"Keyword definition for {canonical_name!r} is missing OWNCD.")
        if "unique_owner" not in raw_definition:
            raise ValueError(f"Keyword definition for {canonical_name!r} is missing unique_owner.")

        default_hard_match = parse_bool(raw_definition.get("hard_match"))
        search_terms = tuple(
            _parse_search_terms(
                raw_definition.get("search_terms"),
                default_hard_match=default_hard_match,
            )
        )
        definition = CanonicalKeyword(
            name=str(canonical_name).strip(),
            keyword_group=group_name,
            owncd=_parse_owncd(raw_definition.get("OWNCD")),
            unique_owner=parse_bool(raw_definition.get("unique_owner")),
            search_terms=search_terms,
        )
        validation_errors = validate_definition(definition)
        if validation_errors:
            raise ValueError(f"Invalid keyword definition for {canonical_name!r}: {validation_errors}")

        group_keywords.setdefault(group_name, []).extend(search_terms)
        definitions[canonical_name] = definition

    groups = {
        name: KeywordGroup(name=name, keywords=tuple(keywords))
        for name, keywords in group_keywords.items()
    }
    return groups, definitions


def parse_bool(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"1", "true", "yes", "y"}:
        return True
    if token in {"", "0", "false", "no", "n"}:
        return False
    raise ValueError(f"Unrecognized boolean value in keyword resources: {value!r}")


def _parse_owncd(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return int(value)


def _parse_search_terms(value: object, *, default_hard_match: bool) -> list[Keyword]:
    if isinstance(value, dict):
        return _parse_keyed_search_terms(value)
    if not isinstance(value, list):
        raise ValueError(f"search_terms must be a list or object; got {type(value).__name__}")

    keywords: list[Keyword] = []
    for item in value:
        if isinstance(item, str):
            keywords.append(Keyword(value=_clean_keyword_value(item), hard_match=default_hard_match))
            continue
        if isinstance(item, dict):
            keywords.append(
                Keyword(
                    value=_clean_keyword_value(item.get("value")),
                    acronym=parse_bool(item.get("acronym")),
                    hard_match=parse_bool(item.get("hard_match")) if "hard_match" in item else default_hard_match,
                )
            )
            continue
        raise ValueError(f"Unsupported search term entry: {item!r}")
    return keywords


def _parse_keyed_search_terms(value: Mapping[object, object]) -> list[Keyword]:
    keywords: list[Keyword] = []
    for term, metadata in value.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"Search term metadata for {term!r} must be an object.")
        if "acronym" not in metadata:
            raise ValueError(f"Search term metadata for {term!r} is missing acronym.")
        if "hard_match" not in metadata:
            raise ValueError(f"Search term metadata for {term!r} is missing hard_match.")
        keywords.append(
            Keyword(
                value=_clean_keyword_value(term),
                acronym=parse_bool(metadata.get("acronym")),
                hard_match=parse_bool(metadata.get("hard_match")),
            )
        )
    return keywords


def _strip_json_line_comments(raw_text: str) -> str:
    return "\n".join(
        line
        for line in raw_text.splitlines()
        if not line.lstrip().startswith("//")
    )


def _clean_keyword_value(value: object) -> str:
    return str(value or "").strip().strip("'").strip('"')
