from __future__ import annotations

from pathlib import PureWindowsPath

from ..helpers.logging import PAD_EVENTS, logged_stage
from ..helpers.models import ResolvedAsset


SCIENCEBASE_ITEM_PAGE_URL = "https://www.sciencebase.gov/catalog/item/{}"
SCIENCEBASE_FILE_GET_URL = "https://www.sciencebase.gov/catalog/file/get/{}?name={}"

# (first year, last year, release, ScienceBase item id, filename, behind captcha). Releases
# without a direct national download have no item id and are rejected when requested.
# ScienceBase moved 3.0 and later to S3, which only serves them after a captcha in a browser.
_RELEASES = (
    (2009, 2011, "PAD-US 1.0-1.2", None, None, False),
    (2012, 2015, "PAD-US 1.3", None, None, False),
    (2016, 2017, "PAD-US 1.4", "56bba648e4b08d617f657960", "PADUS1_4Arc10gdb.zip", False),
    (2018, 2019, "PAD-US 2.0", "5b030c7ae4b0da30c1c1d6de", "PADUS2_0_GDB_Arc10x.zip", False),
    (2020, 2021, "PAD-US 2.1", "5f186a2082cef313ed843257", "PAD_US2_1_GDB.zip", False),
    (2022, 2023, "PAD-US 3.0", "61794fc2d34ea58c3c6f9f69", "PADUS3_0Geodatabase.zip", True),
    (2024, 2024, "PAD-US 4.0", "652ef930d34edd15305a9b03", "PADUS4_0Geodatabase.zip", True),
    (2025, 2025, "PAD-US 4.1", "652d4fc5d34e44db0e2ee45e", "PADUS4_1Geodatabase.zip", True),
)


def resolve_pad(year: int, *, logger=None) -> ResolvedAsset:
    with logged_stage(logger, "pad", PAD_EVENTS, {"year": year}) as stage:
        version, item_id, filename, needs_captcha = _release_for(year)
        item_url = SCIENCEBASE_ITEM_PAGE_URL.format(item_id)
        asset = ResolvedAsset(
            dataset_key="pad_us",
            category="pad",
            description="PAD-US national geodatabase zip bundle",
            requested_year=year,
            source_version=version,
            filename=filename,
            url=item_url if needs_captcha else SCIENCEBASE_FILE_GET_URL.format(item_id, filename),
            source_url=item_url,
            relative_path=str(PureWindowsPath("pad", filename)),
            file_format="zip",
            manual_download=needs_captcha,
        )
        stage.row_count = 1
        stage.details = {"filename": filename, "source_version": version}
    return asset


def _release_for(year: int) -> tuple[str, str, str, bool]:
    for first_year, last_year, version, item_id, filename, needs_captcha in _RELEASES:
        if first_year <= year <= last_year:
            if item_id is None:
                raise ValueError(
                    "PAD does not have a directly downloadable national release fixture for "
                    f"{year}. Mapped window: {version}."
                )
            return version, item_id, filename, needs_captcha
    raise ValueError(f"No PAD release window is configured for {year}.")
