"""Resample orthomosaics (GeoTIFF or ECW) to a fixed GSD as tiled GeoTIFF.

Projected rasters keep their CRS. Geographic rasters (degrees) are reprojected to the SIRGAS 2000 /
UTM zone of their centre, since the GSD is defined in metres. Output has an alpha band marking pixels
outside the source footprint.
"""

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml
from pyproj import CRS
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info

from aedes.classes import PROJECT_ROOT
from aedes.gdal_tools import gdal_info, run_gdal

RASTER_SUFFIXES = {".tif", ".tiff", ".ecw", ".jp2", ".vrt"}
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"
DEFAULT_METADATA = PROJECT_ROOT / "data" / "metadata.csv"
EXCLUDED = "excluded"  # value of metadata.csv `split` for rasters left out of the dataset
TEST = "test"  # value of metadata.csv `split` for the test city (never in training)
LOCAL_EXCLUDED = "excluded_rasters.txt"  # local list of rasters left out, next to metadata.csv (not versioned)


def safe_stem(path: str | Path) -> str:
    """ASCII, lowercase file stem: 'ORTO_ÁREA_D4.tif' -> 'orto_area_d4'."""
    stem = unicodedata.normalize("NFKD", Path(path).stem).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def utm_crs_for(lon: float, lat: float, datum: str = "SIRGAS 2000") -> CRS:
    """Projected UTM CRS (given datum) covering a lon/lat point."""
    infos = query_utm_crs_info(
        datum_name=datum,
        area_of_interest=AreaOfInterest(lon, lat, lon, lat),
    )
    if not infos:
        raise ValueError(f"No {datum} UTM CRS for lon={lon}, lat={lat}")
    return CRS.from_epsg(infos[0].code)


def target_crs(src_crs: CRS, center_lonlat: tuple[float, float]) -> CRS:
    """Keep projected CRSs (normalised to EPSG when identifiable); send geographic ones to the local
    SIRGAS 2000 UTM zone."""
    if src_crs.is_projected:
        epsg = src_crs.to_epsg(min_confidence=70)
        return CRS.from_epsg(epsg) if epsg else src_crs
    return utm_crs_for(*center_lonlat)


def gdalwarp_args(
    src: str | Path,
    dst: str | Path,
    gsd: float,
    resampling: str,
    t_srs: CRS,
    warp_memory_mb: int = 2048,
) -> list[str]:
    """Command line for gdalwarp producing a tiled, compressed GeoTIFF aligned to the GSD grid."""
    epsg = t_srs.to_epsg()
    return [
        "gdalwarp",
        "-overwrite",
        "-t_srs", f"EPSG:{epsg}" if epsg else t_srs.to_wkt(),
        "-tr", str(gsd), str(gsd),
        "-tap",
        "-r", resampling,
        "-dstalpha",
        "-multi",
        "-wo", "NUM_THREADS=ALL_CPUS",
        "-wm", str(warp_memory_mb),
        "-of", "GTiff",
        "-co", "TILED=YES",
        "-co", "COMPRESS=DEFLATE",
        "-co", "PREDICTOR=2",
        "-co", "BIGTIFF=YES",
        "-co", "NUM_THREADS=ALL_CPUS",
        str(src),
        str(dst),
    ]


def raster_crs_and_center(info: dict) -> tuple[CRS, tuple[float, float]]:
    """Source CRS and lon/lat centre from gdalinfo -json output."""
    crs = CRS.from_wkt(info["coordinateSystem"]["wkt"])
    if crs.is_bound:  # e.g. UTM + TOWGS84 transformation exported by ArcGIS
        crs = crs.source_crs
    ring = info["wgs84Extent"]["coordinates"][0][:-1]  # closed ring; drop the repeated vertex
    lon = sum(p[0] for p in ring) / len(ring)
    lat = sum(p[1] for p in ring) / len(ring)
    return crs, (lon, lat)


def resample(
    src: str | Path,
    out_dir: str | Path,
    gsd: float,
    resampling: str = "lanczos",
    env_script: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Resample one raster to `gsd` metres per pixel; returns the output path."""
    src = Path(src)
    dst = Path(out_dir) / f"{safe_stem(src)}.tif"
    if dst.exists() and not overwrite:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    crs, center = raster_crs_and_center(gdal_info(src, env_script))
    tmp = dst.with_suffix(".tmp.tif")
    run_gdal(gdalwarp_args(src, tmp, gsd, resampling, target_crs(crs, center)), env_script)
    tmp.replace(dst)
    return dst


def split_stems(metadata_csv: str | Path, split: str) -> set[str]:
    """Safe stems of rasters with the given `split` in metadata.csv (empty if no file)."""
    path = Path(metadata_csv)
    if not path.is_file():
        return set()
    meta = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {safe_stem(f) for f in meta.loc[meta["split"].str.strip() == split, "raster_file"]}


def excluded_stems(metadata_csv: str | Path) -> set[str]:
    """Safe stems of rasters left out of the dataset: `split` = "excluded" in metadata.csv, plus the files
    listed in excluded_rasters.txt next to it (optional local list, one file per line, not versioned)."""
    stems = split_stems(metadata_csv, EXCLUDED)
    local = Path(metadata_csv).with_name(LOCAL_EXCLUDED)
    if local.is_file():
        lines = (ln.strip() for ln in local.read_text(encoding="utf-8").splitlines())
        stems |= {safe_stem(ln) for ln in lines if ln and not ln.startswith("#")}
    return stems


def list_rasters(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in RASTER_SUFFIXES)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="raster file or folder")
    parser.add_argument("--out", default="data/resampled")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--gsd", type=float, help="overrides gsd_m from the config")
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gsd = args.gsd or cfg["gsd_m"]
    excluded = excluded_stems(args.metadata)
    for src in list_rasters(args.input):
        if safe_stem(src) in excluded:
            print(f"{src.name}: skipped (excluded in metadata.csv)", flush=True)
            continue
        print(f"{src.name} -> ", end="", flush=True)
        dst = resample(src, args.out, gsd, cfg["resampling"], cfg.get("gdal_env_script"), args.overwrite)
        print(dst, flush=True)


if __name__ == "__main__":
    main()
