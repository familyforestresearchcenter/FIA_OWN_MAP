from __future__ import annotations

import zipfile
from pathlib import Path


def open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise ValueError(
            f"{path.name} is not a readable zip archive. "
            "The reference download may have returned an HTML page instead of the dataset."
        ) from error
