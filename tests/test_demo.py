import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin

from aedes import demo
from aedes.classes import PROJECT_ROOT

ORIGIN = (451200.0, 7558360.0)
LIMITS = {"accepted_formats": [".tif", ".tiff"], "max_file_mb": 5, "max_area_km2": 0.25,
          "outputs": {"occurrence_map": True, "report": True, "detections": True}}
INF = {"tile_size": 64, "overlap": 0.2, "gsd_m": 0.05, "resampling": "lanczos", "background_tolerance": 6,
       "min_valid_fraction": 0.02, "batch_size": 3, "iou": 0.5, "ios": 0.7, "cross_class_iou": 0.7,
       "model": "weights/best.pt", "conf": 0.3}


def _tif(path, crs="EPSG:31982", transform=None, width=150, height=64, red=True):
    data = np.full((3, height, width), 120, np.uint8)
    if red:
        data[:, 20:32, 58:70] = np.array([220, 10, 10], np.uint8)[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=3, dtype="uint8", crs=crs,
                       transform=transform or from_origin(*ORIGIN, 0.05, 0.05)) as dst:
        dst.write(data)
    return path


class TankFinder:
    """Fake model: one water_tank box around the red pixels of each window."""

    def predict(self, images):
        out = []
        for bgr in images:
            ys, xs = np.nonzero((bgr[:, :, 2] > 180) & (bgr[:, :, 1] < 60))
            out.append(np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 0.9, 2]]) if len(xs)
                       else np.zeros((0, 6)))
        return out


def test_extent_projected_and_geographic(tmp_path):
    assert demo.raster_extent_km2(_tif(tmp_path / "a.tif")) == pytest.approx(150 * 64 * 0.05 ** 2 / 1e6)
    geo = _tif(tmp_path / "g.tif", "EPSG:4326", from_origin(-51.37, -22.12, 1e-5, 1e-5), 100, 100)
    assert demo.raster_extent_km2(geo) == pytest.approx(0.103 * 0.111, rel=0.02)     # ~103 m x 111 m


def test_check_upload_limits(tmp_path):
    ok = _tif(tmp_path / "ok.tif")
    assert demo.check_upload(ok, LIMITS) > 0
    (tmp_path / "x.ecw").write_bytes(b"0")
    with pytest.raises(demo.UploadError, match="Formato"):
        demo.check_upload(tmp_path / "x.ecw", LIMITS)
    with pytest.raises(demo.UploadError, match="km²"):
        demo.check_upload(ok, LIMITS | {"max_area_km2": 1e-6})
    with pytest.raises(demo.UploadError, match="MB"):
        demo.check_upload(ok, LIMITS | {"max_file_mb": 1e-6})
    nocrs = tmp_path / "nocrs.tif"
    with rasterio.open(nocrs, "w", driver="GTiff", width=8, height=8, count=1, dtype="uint8") as dst:
        dst.write(np.zeros((1, 8, 8), np.uint8))
    with pytest.raises(demo.UploadError, match="CRS"):
        demo.check_upload(nocrs, LIMITS)
    (tmp_path / "bad.tif").write_bytes(b"not a tiff")
    with pytest.raises(demo.UploadError, match="GeoTIFF"):
        demo.check_upload(tmp_path / "bad.tif", LIMITS)


def test_run_demo_produces_map_report_and_detections(tmp_path):
    report_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "report.yaml").read_text(encoding="utf-8"))
    report_cfg["model_metrics_csv"] = None
    report_cfg["footprint_simplify_m"] = 0.1          # the synthetic raster is only 7.5 m x 3.2 m
    res = demo.run_demo(_tif(tmp_path / "Meu Recorte.tif"), tmp_path / "out", LIMITS, INF, report_cfg, TankFinder())
    assert res["counts"] == {"water_tank": 1} and res["dir"].name == "meu_recorte"
    assert {"map", "report", "geojson", "csv"} <= set(res)
    assert "não indica presença de larvas" in res["report"].read_text(encoding="utf-8")
    off = demo.run_demo(_tif(tmp_path / "b.tif"), tmp_path / "out", LIMITS | {"outputs": {"detections": False}},
                        INF, report_cfg, TankFinder())
    assert "geojson" not in off and "map" in off


def test_demo_config_is_consistent():
    cfg = demo.load_demo_config()
    assert cfg["device"] == "cpu" and cfg["sahi"] is False and cfg["max_area_km2"] > 0
    inf = demo.inference_config(cfg)
    assert inf["device"] == "cpu" and inf["half"] is False and inf["sahi"] is False
