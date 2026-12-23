from __future__ import annotations

from pathlib import Path

import pytest

from configure_input_reference_data.src.helpers.manual_download import wait_for_browser_download
from configure_input_reference_data.src.schemas.models import ResolvedAsset


def _asset() -> ResolvedAsset:
    return ResolvedAsset(
        dataset_key="pad_us",
        category="pad",
        description="PAD-US",
        requested_year=2025,
        source_version="PAD-US 4.1",
        filename="PADUS4_1Geodatabase.zip",
        url="https://example.com/request",
        source_url="https://example.com/item",
        relative_path="pad\\PADUS4_1Geodatabase.zip",
        file_format="zip",
        manual_download=True,
    )


def test_wait_opens_page_and_returns_saved_file(tmp_path: Path) -> None:
    opened: list[str] = []

    def open_page(url: str) -> None:
        opened.append(url)
        (tmp_path / "PADUS4_1Geodatabase.zip").write_bytes(b"PK\x03\x04data")

    got = wait_for_browser_download(
        _asset(), downloads_dir=tmp_path, open_page=open_page, is_interactive=lambda: True, poll_seconds=0.01
    )

    assert opened == ["https://example.com/request"]
    assert got == tmp_path / "PADUS4_1Geodatabase.zip"


def test_wait_fails_with_instructions_when_not_interactive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="https://example.com/request"):
        wait_for_browser_download(_asset(), downloads_dir=tmp_path, is_interactive=lambda: False)


def test_wait_times_out_when_file_never_appears(tmp_path: Path) -> None:
    with pytest.raises(TimeoutError):
        wait_for_browser_download(
            _asset(),
            downloads_dir=tmp_path,
            open_page=lambda _: None,
            is_interactive=lambda: True,
            timeout_seconds=0.05,
            poll_seconds=0.01,
        )
