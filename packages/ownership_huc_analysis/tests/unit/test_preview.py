import importlib.util
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def _load_run_huc_preview_module():
    package_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("run_huc_preview", package_root / "run_huc_preview.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_read_codes_decimates_and_colors_known_codes(tmp_path: Path) -> None:
    module = _load_run_huc_preview_module()
    path = tmp_path / "synthetic.tif"
    array = np.zeros((8, 8), dtype=np.uint8)
    array[:, 4:] = 1
    with rasterio.open(path, "w", driver="GTiff", height=8, width=8, count=1, dtype="uint8",
                       crs="EPSG:5070", transform=from_origin(0, 8, 1, 1)) as dataset:
        dataset.write(array, 1)

    codes, bounds, crs = module.read_codes(path, max_pixels=4)
    got = module.color_lookup()[codes]

    expected_shape = (4, 4, 4)
    assert got.shape == expected_shape
    assert tuple(bounds) == (0, 0, 8, 8)
    assert crs.to_string() == "EPSG:5070"
    expected_nodata = [0, 0, 0, 0]
    assert got[0, 0].tolist() == expected_nodata
    assert got[0, 3, 3] == 255
    assert got[0, 3, :3].tolist() == module.color_lookup()[1, :3].tolist()
