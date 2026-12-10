from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path


PACKAGE_DATA_FILES = (
    "default_ownership_classes.json",
    "default_landcover_classes.json",
    "default_final_encodings.json",
)


@lru_cache(maxsize=1)
def _package_data_dir() -> Path:
    return Path(files("ownership_pipeline").joinpath("package_data"))


@lru_cache(maxsize=None)
def _named_payload(filename: str) -> dict[str, object]:
    return json.loads((_package_data_dir() / filename).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def encoding_dictionary_payload() -> dict[str, object]:
    payload: dict[str, object] = {}
    for filename in PACKAGE_DATA_FILES:
        payload.update(_named_payload(filename))
    return payload


@lru_cache(maxsize=1)
def ownership_classes() -> tuple[dict[str, object], ...]:
    return tuple(encoding_dictionary_payload()["ownership_classes"])


@lru_cache(maxsize=1)
def landcover_classes() -> tuple[dict[str, object], ...]:
    return tuple(encoding_dictionary_payload()["landcover_classes"])


@lru_cache(maxsize=1)
def final_encoded_codes() -> tuple[dict[str, object], ...]:
    return tuple(encoding_dictionary_payload()["final_encoded_codes"])


@lru_cache(maxsize=1)
def ownership_codes() -> set[int]:
    codes: set[int] = set()
    for entry in ownership_classes():
        codes.add(int(entry["code"]))
    return codes


@lru_cache(maxsize=1)
def landcover_codes() -> tuple[int, ...]:
    return tuple(int(entry["code"]) for entry in landcover_classes())
