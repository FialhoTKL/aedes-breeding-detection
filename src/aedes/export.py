"""Export of georeferenced detections: GeoJSON (WGS84), CSV, annotated preview image and run.json.

Every detection carries class_id, class_name, confidence, its box in pixels of the input raster
(x_min, y_min, x_max, y_max), the box centre in pixels (cx_px, cy_px), the box polygon (GeoJSON
geometry / WKT in the CSV), its area in m², lat and lon of the centre and the source raster.
Detections are *potential* breeding sites; outputs never claim larvae are present.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling

from aedes.georef import WGS84, boxes_to_lonlat, boxes_to_raster_pixels, geodesic_area_m2, lonlat_polygons

COLUMNS = ["class_id", "class_name", "confidence", "x_min", "y_min", "x_max", "y_max", "cx_px", "cy_px",
           "lat", "lon", "area_m2", "source_raster"]
# BGR colours per class id (pool, tire, water_tank, tarp, trash, ...)
COLORS = [(255, 160, 0), (0, 0, 255), (0, 220, 255), (255, 0, 200), (0, 140, 255), (200, 200, 200)]
DISCLAIMER = "Potenciais criadouros do Aedes aegypti indicados por modelo; não indica presença de larvas."


def detections_table(det: pd.DataFrame, grid, src_transform, src_crs, source_name: str,
                     classes: list[str]) -> gpd.GeoDataFrame:
    """GeoDataFrame (EPSG:4326) with the exported fields; boxes come in the working grid's pixels."""
    boxes = det[["x_min", "y_min", "x_max", "y_max"]].to_numpy(float).reshape(-1, 4)
    if grid.warped:
        px = boxes_to_raster_pixels(boxes, grid.transform, grid.crs, src_transform, src_crs)
    else:
        px = boxes
    geo = boxes_to_lonlat(boxes, grid.transform, grid.crs)
    polygons = lonlat_polygons(geo["corner_lon"], geo["corner_lat"])
    table = pd.DataFrame({
        "class_id": det["class_id"].astype(int).to_numpy(),
        "class_name": [classes[int(c)] if int(c) < len(classes) else str(c) for c in det["class_id"]],
        "confidence": det["confidence"].astype(float).round(4).to_numpy(),
        "x_min": px[:, 0].round(1), "y_min": px[:, 1].round(1),
        "x_max": px[:, 2].round(1), "y_max": px[:, 3].round(1),
        "cx_px": ((px[:, 0] + px[:, 2]) / 2).round(1), "cy_px": ((px[:, 1] + px[:, 3]) / 2).round(1),
        "lat": geo["lat"].round(7), "lon": geo["lon"].round(7),
        "area_m2": geodesic_area_m2(polygons).round(2),
        "source_raster": source_name,
    }, columns=COLUMNS)
    return gpd.GeoDataFrame(table, geometry=polygons, crs=WGS84)


def write_geojson(gdf: gpd.GeoDataFrame, path: Path) -> None:
    path.write_text(gdf.to_json(drop_id=True, ensure_ascii=False), encoding="utf-8")


def write_csv(gdf: gpd.GeoDataFrame, path: Path) -> None:
    table = pd.DataFrame(gdf.drop(columns="geometry"))
    table["geometry_wkt"] = gdf.geometry.to_wkt(rounding_precision=7)
    table.to_csv(path, index=False)


def preview_image(src_path: Path, gdf: gpd.GeoDataFrame, classes: list[str], max_side: int) -> np.ndarray:
    """Decimated BGR view of the input raster with the detection boxes drawn (min. 3 px half-size)."""
    with rasterio.open(src_path) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        h, w = max(1, round(src.height * scale)), max(1, round(src.width * scale))
        bands = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        rgb = src.read(bands, out_shape=(3, h, w), resampling=Resampling.average)
    img = np.ascontiguousarray(rgb[::-1].transpose(1, 2, 0))
    for row in gdf.itertuples():
        x0, y0, x1, y1 = (v * scale for v in (row.x_min, row.y_min, row.x_max, row.y_max))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw, hh = max((x1 - x0) / 2, 3), max((y1 - y0) / 2, 3)
        color = COLORS[min(row.class_id, len(COLORS) - 1)]
        cv2.rectangle(img, (round(cx - hw), round(cy - hh)), (round(cx + hw), round(cy + hh)), color, 2)
    for k, name in enumerate(classes):
        y = 24 + 22 * k
        cv2.rectangle(img, (8, y - 14), (24, y + 2), COLORS[min(k, len(COLORS) - 1)], -1)
        cv2.putText(img, name, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def export_all(det: pd.DataFrame, grid, src_path: Path, out_dir: Path, classes: list[str], cfg: dict,
               stats: dict, preview: bool = True) -> dict[str, Path]:
    """Write detections.geojson, detections.csv, preview.jpg (optional) and run.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(src_path)
    with rasterio.open(src_path) as src:
        src_transform, src_crs = src.transform, src.crs
    gdf = detections_table(det, grid, src_transform, src_crs, src_path.name, classes)
    paths = {"geojson": out_dir / "detections.geojson", "csv": out_dir / "detections.csv"}
    write_geojson(gdf, paths["geojson"])
    write_csv(gdf, paths["csv"])
    if preview:
        paths["preview"] = out_dir / "preview.jpg"
        img = preview_image(src_path, gdf, classes, cfg.get("preview_max_side", 4096))
        cv2.imwrite(str(paths["preview"]), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    run = {
        "description": DISCLAIMER,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_raster": str(src_path),
        "working_grid": {"crs": str(grid.crs), "width": grid.width, "height": grid.height,
                         "gsd_m": cfg["gsd_m"], "warped": grid.warped},
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()},
        "stats": stats,
        "counts_by_class": gdf["class_name"].value_counts().to_dict(),
    }
    paths["run"] = out_dir / "run.json"
    paths["run"].write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths
