import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import box

from aedes.classes import PROJECT_ROOT
from aedes.report import aggregate, br, build, footprint, grid_cells, hexagon_tiles

CLASSES = ["pool", "tire", "water_tank", "tarp", "trash"]
CRS = "EPSG:31982"
X0, Y0 = 451200.0, 7558360.0          # upper-left corner of the synthetic raster (UTM 22S)
TO_WGS = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def _raster(path, width=3000, height=2000, gsd=0.05):
    """150 m x 100 m RGBA raster; the right 20 m are transparent; a white roof inside."""
    data = np.full((4, height, width), 120, np.uint8)
    data[3] = 255
    data[3, :, width - 400:] = 0
    data[:3, 800:900, 1000:1200] = 255           # white roof: must not become a hole
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=4, dtype="uint8",
                       crs=CRS, transform=from_origin(X0, Y0, gsd, gsd)) as dst:
        dst.write(data)
    return path


def _points(xy_utm, classes):
    lon, lat = TO_WGS.transform(*np.array(xy_utm).T)
    return gpd.GeoDataFrame({"class_name": classes, "lat": lat, "lon": lon, "confidence": 0.8, "area_m2": 1.0},
                            geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")


def test_br_number_format():
    assert br(1234.5, 1) == "1.234,5" and br(0.3) == "0,3" and br(None) == "—"


def test_footprint_fills_holes_and_skips_transparent_area(tmp_path):
    area = footprint(_raster(tmp_path / "o.tif"), tolerance=6, max_side=600, simplify_m=0.5, crs=CRS)
    assert area.area.iloc[0] == pytest.approx(130 * 100, rel=0.02)   # 150 m minus the 20 m alpha strip
    assert len(area.iloc[0].interiors) == 0 if area.iloc[0].geom_type == "Polygon" else True


def test_grid_cells_cover_area_exactly():
    area = gpd.GeoSeries([box(X0, Y0 - 100, X0 + 130, Y0)], crs=CRS)
    cells = grid_cells(area, 50, "square")
    assert cells.area.sum() == pytest.approx(130 * 100)
    assert cells["unit_id"].is_unique and len(cells) == 9   # cells aligned to multiples of 50 m: 3 x 3, edges partial


def test_aggregate_counts_by_unit_and_class():
    area = gpd.GeoSeries([box(X0, Y0 - 100, X0 + 100, Y0)], crs=CRS)
    cells = grid_cells(area, 50, "square")
    det = _points([(X0 + 10, Y0 - 10), (X0 + 20, Y0 - 20), (X0 + 60, Y0 - 10),
                   (X0 + 105, Y0 - 10),      # 5 m outside the surveyed area: nearest cell
                   (X0 + 400, Y0 - 10)],     # far away: not counted
                  ["tire", "water_tank", "tire", "pool", "pool"])
    out = aggregate(det, cells, CLASSES)
    assert out["n_total"].sum() == 4
    first = out.loc[out["n_total"].idxmax()]
    assert first["n_total"] == 2 and first["n_tire"] == 1 and first["n_water_tank"] == 1
    assert first["per_ha"] == pytest.approx(2 / 0.25)


def test_build_public_map_hides_individual_detections(tmp_path):
    raster = _raster(tmp_path / "o.tif")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    det = _points([(X0 + 12.3456, Y0 - 23.4567), (X0 + 80, Y0 - 50), (X0 + 90, Y0 - 60)],
                  ["water_tank", "pool", "tire"])                     # tire: inactive class, not reported
    (run_dir / "detections.geojson").write_text(det.to_json(), encoding="utf-8")
    run = {"source_raster": str(raster), "created_utc": "2026-11-20T10:00:00+00:00",
           "working_grid": {"crs": CRS}, "config": {"model": "weights/best.pt", "conf": 0.3, "gsd_m": 0.05},
           "stats": {"seconds": 1.0}}
    (run_dir / "run.json").write_text(json.dumps(run), encoding="utf-8")
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "report.yaml").read_text(encoding="utf-8"))
    cfg["model_metrics_csv"] = None
    paths = build(run_dir, cfg, blocks=None, internal=True)

    lat = repr(float(det["lat"].iloc[0]))[:11]   # 7 decimals, truncated (~1 cm)
    assert lat not in paths["map"].read_text(encoding="utf-8")        # no point coordinates in public map
    assert lat in paths["internal_map"].read_text(encoding="utf-8")
    assert "NÃO PUBLICAR" in paths["internal_map"].read_text(encoding="utf-8")
    report = paths["report"].read_text(encoding="utf-8")
    assert "não indica presença de larvas" in report and "Mapa de ocorrências" not in report.replace(
        "mapa de ocorrências", "")  # the map is always called "mapa de ocorrências"
    agg = gpd.read_file(paths["geojson"])
    assert agg["n_total"].sum() == 2 and {"n_water_tank", "n_pool", "per_ha"} <= set(agg.columns)
    assert "n_tire" not in agg.columns


def test_hexagons_of_100m_side_tile_the_area():
    area = gpd.GeoSeries([box(X0, Y0 - 600, X0 + 800, Y0)], crs=CRS)
    cells = grid_cells(area, 100)                                      # default: hexagons
    assert cells["unit_id"].str.startswith("H").all()
    assert cells.area.sum() == pytest.approx(800 * 600)               # no gaps, no overlaps
    full = cells.area.max()
    assert full == pytest.approx(1.5 * np.sqrt(3) * 100 ** 2)         # ~2.6 ha
    hexes = hexagon_tiles(area.iloc[0].bounds, 100)
    edges = np.diff(np.asarray(hexes[0].exterior.coords), axis=0)
    assert np.allclose(np.hypot(*edges.T), 100)                        # every face is 100 m


def test_hexagon_lattice_is_fixed_across_runs():
    """The same point lands in the same hexagon whatever the surveyed area."""
    from shapely.geometry import Point
    pt = Point(X0 + 333, Y0 - 222)
    small = [h for h in hexagon_tiles((X0, Y0 - 300, X0 + 400, Y0), 100) if h.contains(pt)]
    large = [h for h in hexagon_tiles((X0 - 2000, Y0 - 3000, X0 + 4000, Y0 + 500), 100) if h.contains(pt)]
    assert len(small) == len(large) == 1 and small[0].equals(large[0])


def test_model_metrics_only_active_classes_with_their_mean():
    from aedes.report import model_metrics
    table = pd.DataFrame({"set": ["heldout"] * 3 + ["test"] * 3,
                          "class": ["pool", "tire", "water_tank"] * 2, "instances": [60, 29, 272, 39, 20, 76],
                          "precision": 0.5, "recall": 0.5, "f1": 0.5,
                          "map50": [0.83, 0.44, 0.78, 0.84, 0.0, 0.78], "map50_95": 0.5})
    out = model_metrics(table, ["pool", "water_tank"], {"test": "Indiana"})
    assert "tire" not in set(out["class"])
    mean = out[out["class"] == "all"].set_index("set")
    assert mean.loc["heldout", "map50"] == pytest.approx(0.805) and mean.loc["Indiana", "map50"] == pytest.approx(0.81)
    assert mean.loc["Indiana", "instances"] == 115
    assert model_metrics(table, ["tarp"], {}) is None
