"""Demo helpers for the Gradio app (app/app.py): upload checks and one run from GeoTIFF to map and report.

Limits come from configs/demo.yaml (CPU only, no SAHI, maximum extent and file size).
"""

from __future__ import annotations

import re
from pathlib import Path

import rasterio
import yaml
from pyproj import Geod

from aedes.classes import PROJECT_ROOT, load_classes

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "demo.yaml"


class UploadError(ValueError):
    """Upload rejected by the demo limits; the message is shown to the user (Portuguese)."""


def load_demo_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def raster_extent_km2(path: str | Path) -> float:
    """Area of the raster extent (width x height, nodata borders included) in km², from the header only."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise UploadError("O GeoTIFF não tem sistema de coordenadas (CRS); envie um ortomosaico georreferenciado.")
        if src.crs.is_geographic:
            left, bottom, right, top = src.bounds
            area, _ = Geod(ellps="WGS84").polygon_area_perimeter([left, right, right, left], [bottom, bottom, top, top])
            return abs(area) / 1e6
        t = src.transform
        unit = src.crs.linear_units_factor[1]  # metres per CRS unit
        return abs(t.a * t.e - t.b * t.d) * src.width * src.height * unit ** 2 / 1e6


def check_upload(path: str | Path, cfg: dict) -> float:
    """Raise UploadError when the file breaks a demo limit; return the extent in km²."""
    from aedes.report import br

    path = Path(path)
    if path.suffix.lower() not in cfg["accepted_formats"]:
        raise UploadError(f"Formato {path.suffix or '(sem extensão)'} não aceito: envie um GeoTIFF (.tif).")
    size_mb = path.stat().st_size / 1e6
    if size_mb > cfg["max_file_mb"]:
        raise UploadError(f"O arquivo tem {br(size_mb, 0)} MB; o limite da demo é {br(cfg['max_file_mb'])} MB.")
    try:
        area = raster_extent_km2(path)
    except rasterio.errors.RasterioIOError as e:
        raise UploadError("Não foi possível ler o arquivo como GeoTIFF.") from e
    if area > cfg["max_area_km2"]:
        raise UploadError(f"O recorte cobre {br(area, 2)} km²; o limite da demo é {br(cfg['max_area_km2'])} km². "
                          "Envie uma área menor ou rode o projeto localmente (python -m aedes.inference).")
    return area


def inference_config(cfg: dict) -> dict:
    """configs/inference.yaml adapted to the demo: CPU, no FP16, no SAHI, optional model override."""
    from aedes.inference import load_config

    inf = load_config()
    inf |= {"device": cfg.get("device", "cpu"), "half": False, "sahi": bool(cfg.get("sahi", False))}
    if cfg.get("model"):
        model = Path(cfg["model"])
        inf["model"] = str(model if model.is_absolute() else PROJECT_ROOT / model)
    return inf


def safe_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", Path(name).stem.lower()).strip("_") or "recorte"


def run_demo(path: str | Path, out_root: str | Path, cfg: dict, inf_cfg: dict, report_cfg: dict, predictor) -> dict:
    """Check, detect, export and build the occurrence map and report. Returns paths, counts and stats."""
    from aedes.export import export_all
    from aedes.inference import detect
    from aedes import report

    path = Path(path)
    area = check_upload(path, cfg)
    det, grid, stats = detect(path, inf_cfg, predictor)
    out = Path(out_root) / safe_name(path.name)
    files = export_all(det, grid, path, out, load_classes(), inf_cfg, stats, preview=False)
    built = report.build(out, report_cfg, blocks=None, internal=False)
    names = dict(enumerate(load_classes()))
    counts = det["class_id"].map(names).value_counts().to_dict() if len(det) else {}
    outputs = cfg.get("outputs", {})
    result = {"area_km2": area, "stats": stats, "counts": counts, "dir": out}
    if outputs.get("occurrence_map", True):
        result["map"] = built["map"]
    if outputs.get("report", True):
        result["report"] = built["report"]
    if outputs.get("detections", True):
        result["geojson"], result["csv"] = files["geojson"], files["csv"]
    return result
