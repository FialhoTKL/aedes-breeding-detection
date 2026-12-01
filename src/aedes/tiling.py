"""Split resampled orthomosaics into fixed-size PNG tiles plus a georeferenced index.

Tile name: {prefix}_{YYYYMMDD}_x{col}_y{row}.png, where prefix is "{city}-{site}" from
data/metadata.csv and (col, row) is the pixel offset of the tile's upper-left corner in the resampled
raster. Georeferencing comes from data/tiles/index.csv, never from the PNG.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import yaml
from affine import Affine
from rasterio.windows import Window

from aedes.classes import PROJECT_ROOT
from aedes.resample import excluded_stems, safe_stem

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"
DEFAULT_METADATA = PROJECT_ROOT / "data" / "metadata.csv"
UNKNOWN_DATE = "00000000"
INDEX_COLUMNS = [
    "tile", "image_path", "city", "site", "flight_date", "source_raster",
    "x_off", "y_off", "width", "height", "crs", "transform", "valid_fraction",
]
TILE_RE = re.compile(r"^(?P<prefix>.+)_(?P<date>\d{8})_x(?P<x>\d+)_y(?P<y>\d+)$")


def tile_offsets(length: int, size: int, overlap: float) -> list[int]:
    """Offsets covering [0, length) with tiles of `size` and the given overlap fraction.

    The last tile is aligned to the end of the raster so the border is covered without padding.
    """
    if length <= size:
        return [0]
    step = max(1, round(size * (1 - overlap)))
    offsets = list(range(0, length - size + 1, step))
    if offsets[-1] != length - size:
        offsets.append(length - size)
    return offsets


def tile_name(prefix: str, date: str, x_off: int, y_off: int) -> str:
    return f"{prefix}_{date}_x{x_off}_y{y_off}.png"


def parse_tile_name(name: str) -> dict:
    """Inverse of tile_name: {'prefix', 'date', 'x_off', 'y_off'}."""
    m = TILE_RE.match(Path(name).stem)
    if m is None:
        raise ValueError(f"Not a tile name: {name}")
    return {"prefix": m["prefix"], "date": m["date"], "x_off": int(m["x"]), "y_off": int(m["y"])}


def valid_mask(rgba: np.ndarray, tolerance: int) -> np.ndarray:
    """Boolean (H, W) mask of image pixels: alpha > 0 and not uniform white/black background.

    `rgba` is (bands, H, W) uint8; ECW borders are near-white and lossy, others are black.
    """
    rgb = rgba[:3]
    background = (rgb >= 255 - tolerance).all(axis=0) | (rgb <= tolerance).all(axis=0)
    valid = ~background
    if rgba.shape[0] >= 4:
        valid &= rgba[3] > 0
    return valid


def format_transform(t: Affine) -> str:
    return ",".join(repr(v) for v in (t.a, t.b, t.c, t.d, t.e, t.f))


def parse_transform(s: str) -> Affine:
    return Affine(*map(float, s.split(",")))


@dataclass(frozen=True)
class RasterInfo:
    path: str
    city: str
    site: str
    flight_date: str

    @property
    def prefix(self) -> str:
        return f"{self.city}-{self.site}"


def read_tile(src, x_off: int, y_off: int, size: int) -> np.ndarray:
    """Read a (bands, size, size) window, zero-padding past the raster edge."""
    window = Window(x_off, y_off, size, size)
    return src.read(window=window, boundless=True, fill_value=0)


def _process_row(args) -> list[dict]:
    """Write all tiles in one row of offsets (runs in a worker process)."""
    info, y_off, x_offsets, cfg, images_dir = args
    size, tol, min_valid = cfg["tile_size"], cfg["background_tolerance"], cfg["min_valid_fraction"]
    rows = []
    with rasterio.open(info.path) as src:
        crs = src.crs.to_string()
        for x_off in x_offsets:
            data = read_tile(src, x_off, y_off, size)
            frac = float(valid_mask(data, tol).mean())
            if frac < min_valid:
                continue
            name = tile_name(info.prefix, info.flight_date, x_off, y_off)
            out = images_dir / info.prefix / name
            rgb = np.ascontiguousarray(data[:3].transpose(1, 2, 0)[:, :, ::-1])  # RGB -> BGR for cv2
            cv2.imwrite(str(out), rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            rows.append({
                "tile": name,
                "image_path": out.relative_to(images_dir.parent).as_posix(),
                "city": info.city,
                "site": info.site,
                "flight_date": info.flight_date,
                "source_raster": Path(info.path).name,
                "x_off": x_off,
                "y_off": y_off,
                "width": size,
                "height": size,
                "crs": crs,
                "transform": format_transform(src.transform),
                "valid_fraction": round(frac, 4),
            })
    return rows


def tile_raster(info: RasterInfo, out_dir: str | Path, cfg: dict, workers: int | None = None) -> pd.DataFrame:
    """Tile one raster; returns its index rows (tiles below min_valid_fraction are skipped)."""
    images_dir = Path(out_dir) / "images"
    (images_dir / info.prefix).mkdir(parents=True, exist_ok=True)
    with rasterio.open(info.path) as src:
        xs = tile_offsets(src.width, cfg["tile_size"], cfg["overlap"])
        ys = tile_offsets(src.height, cfg["tile_size"], cfg["overlap"])
    jobs = [(info, y, xs, cfg, images_dir) for y in ys]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(_process_row, jobs):
            rows.extend(chunk)
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)


def update_index(index_path: str | Path, new_rows: pd.DataFrame) -> pd.DataFrame:
    """Replace the rows of the rasters in `new_rows` and write the index sorted by tile name."""
    index_path = Path(index_path)
    if index_path.exists():
        old = pd.read_csv(index_path, dtype={"flight_date": str})
        old = old[~old["source_raster"].isin(new_rows["source_raster"].unique())]
        new_rows = pd.concat([old, new_rows], ignore_index=True)
    new_rows = new_rows.sort_values("tile").reset_index(drop=True)
    new_rows.to_csv(index_path, index=False)
    return new_rows


def indexed_rasters(index_path: str | Path) -> set[str]:
    """File names of the resampled rasters that already have tiles in the index."""
    index_path = Path(index_path)
    if not index_path.exists():
        return set()
    return set(pd.read_csv(index_path, usecols=["source_raster"])["source_raster"])


def raster_info_from_metadata(raster: Path, metadata: pd.DataFrame) -> RasterInfo:
    """Find the metadata row whose raw raster has the same safe stem as the resampled file."""
    match = metadata[metadata["raster_file"].map(safe_stem) == raster.stem]
    if len(match) != 1:
        raise KeyError(f"{raster.name}: expected one row in metadata.csv, found {len(match)}")
    row = match.iloc[0]
    date = str(row["flight_date"]) if pd.notna(row["flight_date"]) else UNKNOWN_DATE
    return RasterInfo(str(raster), row["city"], row["site"], date.replace("-", ""))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="resampled GeoTIFF or folder")
    parser.add_argument("--out", default="data/tiles")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--size", type=int, help="overrides tile_size")
    parser.add_argument("--overlap", type=float, help="overrides overlap")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--retile", action="store_true",
                        help="cut rasters already in index.csv again (tile names may change and orphan labels)")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.size:
        cfg["tile_size"] = args.size
    if args.overlap is not None:
        cfg["overlap"] = args.overlap
    metadata = pd.read_csv(args.metadata, dtype={"flight_date": str, "site": str})
    inp = Path(args.input)
    rasters = [inp] if inp.is_file() else sorted(inp.glob("*.tif"))
    excluded = excluded_stems(args.metadata)
    done = indexed_rasters(Path(args.out) / "index.csv")
    for raster in rasters:
        if raster.stem in excluded:
            print(f"{raster.name}: skipped (excluded in metadata.csv)", flush=True)
            continue
        if raster.name in done and not args.retile:
            # tile names carry the flight date: cutting again after metadata.csv changes would rename
            # tiles that already have labels
            print(f"{raster.name}: skipped (already in index.csv; --retile to cut again)", flush=True)
            continue
        info = raster_info_from_metadata(raster, metadata)
        rows = tile_raster(info, args.out, cfg, args.workers)
        update_index(Path(args.out) / "index.csv", rows)
        print(f"{raster.name}: {len(rows)} tiles ({info.prefix})", flush=True)


if __name__ == "__main__":
    main()
