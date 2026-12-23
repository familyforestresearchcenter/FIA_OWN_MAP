from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
REFERENCE_DOWNLOAD_ROOT = REPO_ROOT / "data" / "reference_layers"


def resolve_reference_year(requested_year: int | None) -> int:
    if requested_year is not None:
        return requested_year
    years = sorted(int(path.name) for path in REFERENCE_DOWNLOAD_ROOT.iterdir() if path.is_dir() and path.name.isdigit())
    if not years:
        raise ValueError("No downloaded reference years were found under data\\reference_layers.")
    return years[-1]


def reference_manifest_path(year: int) -> Path:
    return REFERENCE_DOWNLOAD_ROOT / str(year) / "reference_manifest.json"


def reference_asset_path(year: int, dataset_key: str) -> Path:
    manifest = json.loads(reference_manifest_path(year).read_text(encoding="utf-8"))
    for asset in manifest["assets"]:
        if asset["dataset_key"] == dataset_key:
            return Path(asset["local_path"])
    raise ValueError(f"Could not find {dataset_key} in {reference_manifest_path(year)}.")


def latest_reference_asset_path(dataset_key: str) -> Path | None:
    years = sorted(
        (int(path.name) for path in REFERENCE_DOWNLOAD_ROOT.iterdir() if path.is_dir() and path.name.isdigit()),
        reverse=True,
    )
    for year in years:
        try:
            asset_path = reference_asset_path(year, dataset_key)
        except (FileNotFoundError, ValueError):
            continue
        if asset_path.exists():
            return asset_path
    return None
