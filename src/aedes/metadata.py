"""Fill the computed columns of data/metadata.csv (original GSD, CRS, valid area).

Manual columns (city, site, flight_date, sensor, source, license, split) are preserved.
"""

import argparse
from pathlib import Path

import pandas as pd
import rasterio
import yaml
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.windows import Window

from aedes.gdal_tools import gdal_info
from aedes.resample import DEFAULT_CONFIG, raster_crs_and_center, safe_stem, target_crs
from aedes.tiling import DEFAULT_METADATA, valid_mask


def original_gsd_m(info: dict) -> float:
    """Mean pixel size in metres of a raw raster, from gdalinfo -json (handles degree units)."""
    _, px_w, _, _, _, px_h = info["geoTransform"]  # unrotated rasters
    crs, center = raster_crs_and_center(info)
    if crs.is_projected:
        return (abs(px_w) + abs(px_h)) / 2
    to_utm = Transformer.from_crs(crs, target_crs(crs, center), always_xy=True)
    lon, lat = center
    x0, y0 = to_utm.transform(lon, lat)
    x1, y1 = to_utm.transform(lon + px_w, lat + px_h)
    return (abs(x1 - x0) + abs(y1 - y0)) / 2


def valid_area_km2(path: str | Path, tolerance: int, decimation: int = 8, block: int = 8192) -> float:
    """Area of image pixels (see tiling.valid_mask) in km², read block by block at reduced resolution."""
    valid_px = 0.0
    with rasterio.open(path) as src:
        px_area = abs(src.transform.a * src.transform.e)
        for y in range(0, src.height, block):
            for x in range(0, src.width, block):
                w = Window(x, y, min(block, src.width - x), min(block, src.height - y))
                shape = (src.count, max(1, int(w.height) // decimation), max(1, int(w.width) // decimation))
                data = src.read(window=w, out_shape=shape, resampling=Resampling.nearest)
                valid_px += valid_mask(data, tolerance).mean() * w.width * w.height
    return valid_px * px_area / 1e6


def crs_label(crs: CRS) -> str:
    epsg = crs.to_epsg(min_confidence=70)
    return f"EPSG:{epsg}" if epsg else crs.name


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--resampled", default="data/resampled")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    meta = pd.read_csv(args.metadata, dtype=str, keep_default_na=False)
    for i, row in meta.iterrows():
        if row["split"].strip() == "public":  # public datasets (no raster in data/raw), see public_data.py
            continue
        info = gdal_info(Path(args.raw) / row["raster_file"], cfg.get("gdal_env_script"))
        crs, _ = raster_crs_and_center(info)
        meta.loc[i, "gsd_original_cm"] = f"{original_gsd_m(info) * 100:.2f}"
        meta.loc[i, "crs"] = crs_label(crs)
        resampled = Path(args.resampled) / f"{safe_stem(row['raster_file'])}.tif"
        if resampled.exists():
            area = valid_area_km2(resampled, cfg["background_tolerance"])
            meta.loc[i, "area_km2"] = f"{area:.3f}"
        print(row["raster_file"], meta.loc[i, ["gsd_original_cm", "crs", "area_km2"]].tolist(), flush=True)
    meta.to_csv(args.metadata, index=False)


if __name__ == "__main__":
    main()
