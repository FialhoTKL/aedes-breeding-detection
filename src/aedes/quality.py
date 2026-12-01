"""Image quality screening of tiles: blur and orthomosaic smearing ("melting").

Each tile is split into square blocks. Per block:
- detail: variance of the Laplacian of the grey image (fine edges; low when blurred);
- structure: standard deviation of a Gaussian-smoothed grey image (coarse content).

A block is *smeared* when it has coarse content (structure above a floor, so flat roofs, roads and
water do not count), is not mostly vegetation, and has almost no fine detail. Tile metrics:
- sharpness: median block detail; detail_p90: 90th percentile (the sharpest blocks);
- smear_fraction: share of content blocks that are smeared.

A tile is *blurred* when both sharpness and detail_p90 are low: smooth but sharp scenes (water, crop
fields) keep some sharp blocks and pass. A tile is *smeared* when smear_fraction is high (melting of
tall buildings and stretched edges of the orthomosaic).

Manual review in data/quality_overrides.csv (tile, action = exclude | keep, comment) overrides the
rules. Every tile of a raster left out of the dataset (split = excluded in data/metadata.csv or listed
in data/excluded_rasters.txt) is excluded with reason 'raster'. Metrics are cached in data/tiles/quality.csv.
Tiles flagged with the thresholds in configs/quality.yaml go to data/excluded_tiles.csv (versioned) and
the 'raster' ones to data/excluded_tiles_raster.csv (local, not versioned); annotation sampling and the
splits skip both. Image files are never deleted.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from aedes.classes import PROJECT_ROOT
from aedes.resample import DEFAULT_METADATA, excluded_stems

TILES_DIR = PROJECT_ROOT / "data" / "tiles"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "quality.yaml"
EXCLUDED_FILE = PROJECT_ROOT / "data" / "excluded_tiles.csv"
OVERRIDES_FILE = PROJECT_ROOT / "data" / "quality_overrides.csv"
METRIC_COLUMNS = ["sharpness", "detail_p90", "smear_fraction", "content_blocks"]


def background_mask(bgr: np.ndarray, tolerance: int) -> np.ndarray:
    """True where the pixel is uniform white or black background (outside the footprint)."""
    return (bgr >= 255 - tolerance).all(axis=2) | (bgr <= tolerance).all(axis=2)


def _block_sums(x: np.ndarray, block: int) -> np.ndarray:
    """Sum of x over non-overlapping block x block cells (trailing partial cells dropped)."""
    nby, nbx = x.shape[0] // block, x.shape[1] // block
    return x[:nby * block, :nbx * block].reshape(nby, block, nbx, block).sum(axis=(1, 3))


def block_metrics(gray: np.ndarray, valid: np.ndarray, block: int, sigma: float,
                  min_valid: float = 0.9, vegetation: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(detail, structure, vegetation share) of every block with at least `min_valid` valid pixels.

    Statistics use only valid pixels. Vectorised with masked sums: var = E[x^2] - E[x]^2.
    """
    g = gray.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3).astype(np.float64)
    smooth = cv2.GaussianBlur(g, (0, 0), sigma).astype(np.float64)
    v = valid.astype(np.float64)
    n = _block_sums(v, block)
    keep = n >= min_valid * block * block
    if not keep.any():
        return np.array([]), np.array([]), np.array([])
    n = np.maximum(n, 1)

    def masked_var(x):
        mean = _block_sums(v * x, block) / n
        return np.maximum(_block_sums(v * x * x, block) / n - mean**2, 0)

    detail = masked_var(lap)
    structure = np.sqrt(masked_var(smooth))
    veg = np.zeros_like(n) if vegetation is None else _block_sums(v * vegetation, block) / n
    return detail[keep], structure[keep], veg[keep]


def vegetation_mask(bgr: np.ndarray, exg_threshold: float) -> np.ndarray:
    """Excess green 2G - R - B above the threshold (crops, grass, trees)."""
    b, g, r = (bgr[..., i].astype(np.int16) for i in range(3))
    return (2 * g - r - b) > exg_threshold


def tile_metrics(bgr: np.ndarray, cfg: dict) -> dict[str, float]:
    """Sharpness and smear metrics of one BGR tile (NaN when no block is valid).

    Smear only counts non-vegetation blocks: crops and grass lack fine detail at 5 cm without being
    smeared, while melting affects buildings, roads and bare ground.
    """
    valid = ~background_mask(bgr, cfg["background_tolerance"])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    veg = vegetation_mask(bgr, cfg["vegetation_exg"])
    detail, structure, veg_share = block_metrics(
        gray, valid, cfg["block_size"], cfg["structure_sigma"], vegetation=veg)
    if detail.size == 0:
        return {"sharpness": np.nan, "detail_p90": np.nan, "smear_fraction": np.nan, "content_blocks": 0}
    content = (structure >= cfg["min_structure"]) & (veg_share < cfg["max_vegetation_share"])
    smeared = content & (detail < cfg["smear_detail"])
    return {
        "sharpness": float(np.median(detail)),
        "detail_p90": float(np.percentile(detail, 90)),
        "smear_fraction": float(smeared.sum() / content.sum()) if content.any() else 0.0,
        "content_blocks": int(content.sum()),
    }


def _metrics_file(path: str, cfg: dict) -> dict[str, float]:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return tile_metrics(bgr, cfg)


def compute_quality(index: pd.DataFrame, tiles_dir: Path, cfg: dict, recompute: bool = False,
                    workers: int | None = None) -> pd.DataFrame:
    """Quality metrics per tile, cached in tiles_dir/quality.csv (only missing tiles are computed)."""
    cache = tiles_dir / "quality.csv"
    known = pd.read_csv(cache, index_col="tile") if cache.exists() and not recompute else None
    todo = index if known is None else index[~index["tile"].isin(known.index)]
    parts = [] if known is None else [known]
    if len(todo):
        paths = [str(tiles_dir / p) for p in todo["image_path"]]
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(partial(_metrics_file, cfg=cfg), paths, chunksize=16))
        parts.append(pd.DataFrame(rows, index=pd.Index(todo["tile"].values, name="tile")))
    quality = pd.concat(parts)[METRIC_COLUMNS]
    quality.to_csv(cache)
    return quality


def flag_tiles(quality: pd.DataFrame, cfg: dict) -> pd.Series:
    """Reason for exclusion per tile ('' when kept): 'blur', 'smear' or 'blur+smear'."""
    blur = (quality["sharpness"] < cfg["min_sharpness"]) & (quality["detail_p90"] < cfg["min_detail_p90"])
    smear = (quality["smear_fraction"] > cfg["max_smear_fraction"]) & (
        quality["content_blocks"] >= cfg["min_content_blocks"])
    reason = pd.Series("", index=quality.index)
    reason[blur] = "blur"
    reason[smear] = "smear"
    reason[blur & smear] = "blur+smear"
    return reason


def apply_overrides(reason: pd.Series, overrides: pd.DataFrame) -> pd.Series:
    """Manual review wins: action 'exclude' -> reason 'manual', 'keep' -> ''."""
    reason = reason.copy()
    bad = set(overrides["action"]) - {"exclude", "keep"}
    if bad:
        raise ValueError(f"unknown override action(s): {sorted(bad)}")
    known = overrides[overrides["tile"].isin(reason.index)]
    reason[known.loc[known["action"] == "exclude", "tile"]] = "manual"
    reason[known.loc[known["action"] == "keep", "tile"]] = ""
    return reason


def apply_raster_exclusion(reason: pd.Series, source_raster: pd.Series, excluded: set[str]) -> pd.Series:
    """Tiles cut from a raster with split = excluded in metadata.csv -> reason 'raster'.

    Wins over the rules and the manual overrides: the whole orthophoto is out of the dataset.
    `source_raster` holds the index column (e.g. 'rio_claro.tif'), aligned with `reason`.
    """
    reason = reason.copy()
    hit = source_raster.map(lambda f: Path(f).stem in excluded).to_numpy(bool)
    reason[hit] = "raster"
    return reason


def raster_excluded_file(path: str | Path) -> Path:
    """Local companion of the exclusion list with the tiles of rasters left out (reason 'raster')."""
    return Path(path).with_name(Path(path).stem + "_raster.csv")


def load_excluded(path: str | Path = EXCLUDED_FILE) -> set[str]:
    """Tiles in data/excluded_tiles.csv and in its local companion excluded_tiles_raster.csv (if present)."""
    tiles = set()
    for f in (Path(path), raster_excluded_file(path)):
        if f.is_file():
            tiles |= set(pd.read_csv(f)["tile"])
    return tiles


def contact_sheet(paths: list[Path], labels: list[str], out: Path, cols: int = 6, thumb: int = 320) -> None:
    """Save a grid of downscaled tiles with a caption, for visual review."""
    rows = -(-len(paths) // cols)
    sheet = np.full((rows * (thumb + 24), cols * thumb, 3), 255, np.uint8)
    for i, (p, text) in enumerate(zip(paths, labels)):
        img = cv2.resize(cv2.imread(str(p)), (thumb, thumb), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        y, x = r * (thumb + 24), c * thumb
        sheet[y + 24:y + 24 + thumb, x:x + thumb] = img
        cv2.putText(sheet, text, (x + 4, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", default=str(TILES_DIR))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--recompute", action="store_true", help="ignore the metrics cache")
    parser.add_argument("--dry-run", action="store_true", help="report without writing the exclusion list")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA),
                        help="rasters with split = excluded have all their tiles excluded")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tiles_dir = Path(args.tiles)
    index = pd.read_csv(tiles_dir / "index.csv", dtype={"site": str})
    quality = compute_quality(index, tiles_dir, cfg, args.recompute, args.workers)
    quality = quality.loc[index["tile"]]
    reason = flag_tiles(quality, cfg)
    if OVERRIDES_FILE.is_file():
        reason = apply_overrides(reason, pd.read_csv(OVERRIDES_FILE))
    reason = apply_raster_exclusion(reason, index["source_raster"], excluded_stems(args.metadata))
    prefix = (index["city"] + "-" + index["site"]).values
    table = quality.assign(reason=reason.values, prefix=prefix)
    excluded = table[table["reason"] != ""]

    summary = table.groupby("prefix").agg(
        tiles=("reason", "size"), excluded=("reason", lambda r: (r != "").sum()),
        sharpness_median=("sharpness", "median"), smear_median=("smear_fraction", "median"),
    )
    summary["excluded_pct"] = (100 * summary["excluded"] / summary["tiles"]).round(1)
    print(summary.round(3).to_string())
    print(f"\nExcluded: {len(excluded)} of {len(table)} tiles "
          f"({excluded['reason'].value_counts().to_dict()})")

    labeled = {p.stem for p in (tiles_dir / "labels").rglob("*.txt")}
    hit = [t for t in excluded.index if Path(t).stem in labeled]
    if hit:
        print(f"{len(hit)} excluded tiles already have labels (kept on disk, left out of training)")

    if not args.dry_run:
        out = excluded.reset_index()[["tile", "prefix", "reason", "sharpness", "smear_fraction"]].round(4)
        out = out.sort_values("tile")
        is_raster = out["reason"] == "raster"
        out[~is_raster].to_csv(EXCLUDED_FILE, index=False)
        out[is_raster].to_csv(raster_excluded_file(EXCLUDED_FILE), index=False)   # local, not versioned
        print(f"Written {EXCLUDED_FILE.relative_to(PROJECT_ROOT)} ({(~is_raster).sum()} tiles) and "
              f"{raster_excluded_file(EXCLUDED_FILE).relative_to(PROJECT_ROOT)} ({is_raster.sum()} tiles)")


if __name__ == "__main__":
    main()
