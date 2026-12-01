import json

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from aedes.export import COLUMNS, export_all
from aedes.inference import (
    batched,
    detect,
    merge_detections,
    needs_warp,
    open_at_gsd,
    prefetch,
    window_offsets,
)

CLASSES = ["pool", "tire", "water_tank", "tarp", "trash"]
ORIGIN = (451200.0, 7558360.0)
CFG = {"tile_size": 64, "overlap": 0.2, "gsd_m": 0.05, "resampling": "lanczos", "background_tolerance": 6,
       "min_valid_fraction": 0.02, "batch_size": 3, "iou": 0.5, "ios": 0.7, "cross_class_iou": 0.7,
       "preview_max_side": 256}
SQUARE = (58, 20, 70, 32)  # red object (x0, y0, x1, y1) crossing the right edge of the first window


def _det(rows):
    return pd.DataFrame(rows, columns=["x_min", "y_min", "x_max", "y_max", "confidence", "class_id", "window"])


def test_merge_fuses_object_cut_by_window_edge():
    det = _det([[58, 20, 64, 32, 0.9, 1, 0],     # partial, higher confidence
                [58, 20, 70, 32, 0.8, 1, 1]])    # full box from the next window
    out = merge_detections(det, iou=0.5, ios=0.7, cross_class_iou=0.7)
    assert len(out) == 1
    assert out.loc[0, ["x_min", "x_max"]].tolist() == [58, 70] and out.loc[0, "confidence"] == 0.9


def test_merge_keeps_nested_objects_and_neighbours():
    det = _det([[0, 0, 100, 100, 0.9, 3, 0],     # tarp
                [40, 40, 50, 50, 0.8, 1, 0],     # tyre on the tarp (other class, low IoU)
                [40, 40, 50, 50, 0.7, 1, 0],     # same-window duplicate of the tyre
                [200, 0, 210, 10, 0.6, 1, 1],    # another tyre far away
                [41, 41, 51, 51, 0.6, 2, 1]])    # tyre seen as water tank by another window
    out = merge_detections(det, iou=0.5, ios=0.7, cross_class_iou=0.6)
    assert sorted(out["class_id"].tolist()) == [1, 1, 3]
    assert merge_detections(det.iloc[:0], 0.5, 0.7, 0.7).empty


def test_needs_warp():
    from rasterio.crs import CRS
    utm, geo = CRS.from_epsg(31982), CRS.from_epsg(4326)
    assert not needs_warp(utm, from_origin(*ORIGIN, 0.05, 0.05), 0.05)
    assert not needs_warp(utm, from_origin(*ORIGIN, 0.0502, 0.0502), 0.05)
    assert needs_warp(utm, from_origin(*ORIGIN, 0.04, 0.04), 0.05)
    assert needs_warp(geo, from_origin(-51.5, -22.1, 5e-7, 5e-7), 0.05)


def test_window_offsets_and_batching():
    assert window_offsets(150, 64, 64, 0.2) == [(0, 0), (51, 0), (86, 0)]
    assert [len(b) for b in batched(range(7), 3)] == [3, 3, 1]
    assert list(prefetch(iter(range(5)))) == [0, 1, 2, 3, 4]


def _write(path, crs, transform, width, height):
    data = np.full((3, height, width), 120, np.uint8)
    x0, y0, x1, y1 = SQUARE
    data[:, y0:y1, x0:x1] = np.array([220, 10, 10], np.uint8)[:, None, None]  # red in RGB
    data[:, :, 140:] = 0                                                      # black (nodata) strip
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8",
                       crs=crs, transform=transform) as dst:
        dst.write(data)
    return path


@pytest.fixture
def ortho(tmp_path):
    return _write(tmp_path / "ortho.tif", "EPSG:31982", from_origin(*ORIGIN, 0.05, 0.05), 150, 64)


class RedFinder:
    """Fake model: one 'tire' box around the red pixels of each window."""

    def predict(self, images):
        out = []
        for bgr in images:
            ys, xs = np.nonzero((bgr[:, :, 2] > 180) & (bgr[:, :, 1] < 60) & (bgr[:, :, 0] < 60))
            out.append(np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9, 1]]) if len(xs)
                       else np.zeros((0, 6)))
        return out


def test_detect_merges_windows_and_exports(ortho, tmp_path):
    det, grid, stats = detect(ortho, CFG, RedFinder())
    assert not grid.warped and stats["windows_total"] == 3 and stats["windows_predicted"] == 3
    assert stats["raw_detections"] == 2 and len(det) == 1          # partial + full box -> one object
    assert det.loc[0, ["x_min", "y_min", "x_max", "y_max"]].tolist() == list(SQUARE)

    paths = export_all(det, grid, ortho, tmp_path / "out", CLASSES, CFG, stats)
    gj = json.loads(paths["geojson"].read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 1
    props = gj["features"][0]["properties"]
    assert list(props) == COLUMNS and props["class_name"] == "tire"
    assert props["area_m2"] == pytest.approx(12 * 12 * 0.05 ** 2, rel=0.003)
    assert props["source_raster"] == "ortho.tif"
    # centre of the box -> coordinates of the raster
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(31982, 4326, always_xy=True).transform(ORIGIN[0] + 64 * 0.05,
                                                                            ORIGIN[1] - 26 * 0.05)
    assert props["lon"] == pytest.approx(lon, abs=1e-6) and props["lat"] == pytest.approx(lat, abs=1e-6)
    csv = pd.read_csv(paths["csv"])
    assert list(csv.columns) == COLUMNS + ["geometry_wkt"]
    assert paths["preview"].exists()
    run = json.loads(paths["run"].read_text(encoding="utf-8"))
    assert run["counts_by_class"] == {"tire": 1} and "larvas" in run["description"]


def test_coarser_raster_is_warped_to_5cm_and_boxes_return_to_input_pixels(tmp_path):
    src = _write(tmp_path / "ortho_10cm.tif", "EPSG:31982", from_origin(*ORIGIN, 0.10, 0.10), 150, 64)
    with open_at_gsd(src, 0.05) as (_, grid):
        assert grid.warped and grid.width == 300 and abs(grid.transform.a - 0.05) < 1e-9
    det, grid, stats = detect(src, CFG, RedFinder())
    assert len(det) == 1
    paths = export_all(det, grid, src, tmp_path / "out10", CLASSES, CFG, stats, preview=False)
    box = pd.read_csv(paths["csv"]).loc[0, ["x_min", "y_min", "x_max", "y_max"]].to_numpy(float)
    assert np.allclose(box, SQUARE, atol=1.0)                      # back in the 10 cm input grid


def test_geographic_raster_goes_to_utm(tmp_path):
    src = _write(tmp_path / "ortho_deg.tif", "EPSG:4326", from_origin(-51.47, -22.12, 1e-6, 1e-6), 150, 64)
    with open_at_gsd(src, 0.05) as (_, grid):
        assert grid.warped and grid.crs.is_projected and abs(grid.transform.a - 0.05) < 1e-9
