from __future__ import annotations

import sys
import webbrowser
from pathlib import Path
from time import monotonic, sleep
from typing import Callable

from ..schemas.models import ResolvedAsset


DEFAULT_TIMEOUT_SECONDS = 30 * 60


def wait_for_browser_download(
    asset: ResolvedAsset,
    *,
    downloads_dir: Path | None = None,
    open_page: Callable[[str], object] = webbrowser.open,
    is_interactive: Callable[[], bool] = lambda: sys.stdin.isatty(),
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    poll_seconds: float = 2.0,
) -> Path:
    """Open the asset's request page and wait for the user to save its file into the Downloads folder.

    Used for sources that sit behind a captcha. Returns the saved file once its size stops changing.
    """
    downloads_dir = downloads_dir or Path.home() / "Downloads"
    expected = downloads_dir / asset.filename
    if not is_interactive():
        raise ValueError(
            f"{asset.filename} requires a manual browser download (captcha). Open {asset.url}, "
            f"save the file as {expected}, then rerun."
        )

    print(
        f"\n{asset.filename} ({asset.source_version}) is behind a captcha and must be downloaded by hand.\n"
        f"  1. In the browser page that just opened ({asset.url}), click the {asset.filename} link\n"
        "     and complete the captcha. When the transfer shows COMPLETED, click Download File.\n"
        f"  2. Save the file as {expected}\n"
        "Waiting for the file (Ctrl+C to cancel)...",
        flush=True,
    )
    open_page(asset.url)

    deadline = monotonic() + timeout_seconds
    last_size = -1
    while monotonic() < deadline:
        size = expected.stat().st_size if expected.exists() else 0
        if size > 0 and size == last_size:
            return expected
        last_size = size
        sleep(poll_seconds)
    raise TimeoutError(f"Timed out after {timeout_seconds:.0f}s waiting for {expected}.")
