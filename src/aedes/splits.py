"""Train / val / test splits of the reviewed tiles (Phase 4).

- test: every reviewed tile of the test city (metadata.csv split = test); never in train or val.
- val: spatial blocks. Each raster is cut into square blocks of `block_size_px` (in the 5 cm raster);
  a tile belongs to the block holding its centre. Per raster, random blocks go to val until it holds
  about `val_fraction` of that raster's instances. Rasters with fewer than `min_blocks_for_val`
  labelled blocks stay entirely in train. Objects cluster in a few blocks (tyres above all), so
  `n_trials` seeds are tried and the split whose per-class val share is closest to `val_fraction`,
  with the fewest instances lost to the overlap purge, is kept.
- train: the rest, minus tiles whose footprint overlaps a val tile of the same raster (tiles overlap
  by 20%, so neighbours across a block border share pixels), and minus surplus negatives: train keeps
  at most `max_train_negative_fraction` of tiles without objects. Val and test keep every negative,
  so their precision reflects the real scene.

Only reviewed tiles (with a .txt) that passed quality screening are used. Outputs in data/splits/:
train.txt, val.txt, test.txt (one image per line, './' = relative to the list, as Ultralytics reads
them) and assignment.csv (every reviewed tile with its block, split and reason when unused).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from aedes.annotations import TILES_DIR, from_rasters, label_table
from aedes.classes import PROJECT_ROOT, load_classes
from aedes.quality import load_excluded
from aedes.resample import DEFAULT_METADATA, TEST, split_stems

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "splits.yaml"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
UNUSED = "unused"


def tile_table(labels: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """One row per reviewed tile: footprint from the index plus instance counts per class."""
    counts = (labels[labels["class_id"] >= 0].groupby(["tile", "class_id"]).size()
              .unstack(fill_value=0))
    tiles = index[index["tile"].isin(labels["tile"])].set_index("tile")
    tiles = tiles[["image_path", "city", "site", "source_raster", "x_off", "y_off", "width", "height"]]
    tiles = tiles.join(counts.add_prefix("n_"), how="left").fillna(0)
    n_cols = [c for c in tiles.columns if str(c).startswith("n_")]
    tiles[n_cols] = tiles[n_cols].astype(int)
    tiles["instances"] = tiles[n_cols].sum(axis=1)
    return tiles


def assign_blocks(tiles: pd.DataFrame, block_px: int) -> pd.Series:
    """Spatial block of each tile: '{raster stem}:{bx}_{by}' of the block holding the tile centre."""
    bx = ((tiles["x_off"] + tiles["width"] / 2) // block_px).astype(int)
    by = ((tiles["y_off"] + tiles["height"] / 2) // block_px).astype(int)
    stem = tiles["source_raster"].map(lambda f: Path(f).stem)
    return stem + ":" + bx.astype(str) + "_" + by.astype(str)


def choose_val_blocks(tiles: pd.DataFrame, val_fraction: float, min_blocks: int, seed: int,
                      max_overshoot: float = 1.5) -> set[str]:
    """Per raster, random blocks until val holds about val_fraction of the raster's instances.

    A block is skipped when it would push val past max_overshoot x the raster's target.
    """
    rng = np.random.default_rng(seed)
    chosen: set[str] = set()
    for _, group in tiles.groupby("source_raster", sort=True):
        per_block = group.groupby("block")["instances"].sum()
        labelled = per_block[per_block > 0]
        if len(labelled) < min_blocks:
            continue
        target = val_fraction * per_block.sum()
        got = 0
        for block in rng.permutation(labelled.index.to_numpy()):
            if got >= target:
                break
            # skip a block that would take val far past the target (keeps instances for train);
            # a raster whose blocks are all too big for its target stays in train
            if got + per_block[block] > max_overshoot * target:
                continue
            chosen.add(block)
            got += per_block[block]
    return chosen


def overlaps_val(tiles: pd.DataFrame, is_val: pd.Series) -> pd.Series:
    """True for non-val tiles whose footprint intersects a val tile of the same raster."""
    out = pd.Series(False, index=tiles.index)
    for _, group in tiles.groupby("source_raster"):
        val = group[is_val.loc[group.index]]
        rest = group[~is_val.loc[group.index]]
        if val.empty or rest.empty:
            continue
        x0, y0 = rest["x_off"].to_numpy()[:, None], rest["y_off"].to_numpy()[:, None]
        x1, y1 = x0 + rest["width"].to_numpy()[:, None], y0 + rest["height"].to_numpy()[:, None]
        vx0, vy0 = val["x_off"].to_numpy()[None], val["y_off"].to_numpy()[None]
        vx1, vy1 = vx0 + val["width"].to_numpy()[None], vy0 + val["height"].to_numpy()[None]
        hit = ((x0 < vx1) & (vx0 < x1) & (y0 < vy1) & (vy0 < y1)).any(axis=1)
        out.loc[rest.index] = hit
    return out


def cap_negatives(is_negative: pd.Series, max_fraction: float, seed: int) -> pd.Series:
    """Mask of tiles to keep so that negatives are at most max_fraction of the kept tiles."""
    keep = pd.Series(True, index=is_negative.index)
    n_pos = int((~is_negative).sum())
    n_neg = int(is_negative.sum())
    allowed = int(np.floor(max_fraction * n_pos / (1 - max_fraction))) if max_fraction < 1 else n_neg
    if n_neg > allowed:
        rng = np.random.default_rng(seed)
        neg = is_negative[is_negative].index.to_numpy()
        keep.loc[rng.choice(neg, n_neg - allowed, replace=False)] = False
    return keep


def make_splits(tiles: pd.DataFrame, test_stems: set[str], cfg: dict, seed: int | None = None) -> pd.DataFrame:
    """Add columns block, split (train | val | test | unused) and reason to the tile table."""
    seed = cfg["seed"] if seed is None else seed
    tiles = tiles.copy()
    tiles["block"] = assign_blocks(tiles, cfg["block_size_px"])
    tiles["reason"] = ""
    is_test = from_rasters(tiles, test_stems)
    dev = tiles[~is_test]
    val_blocks = choose_val_blocks(dev, cfg["val_fraction"], cfg["min_blocks_for_val"], seed,
                                   cfg.get("max_overshoot", 1.5))
    split = pd.Series("train", index=tiles.index)
    split[is_test] = "test"
    split[tiles["block"].isin(val_blocks) & ~is_test] = "val"

    overlap = overlaps_val(tiles[~is_test], split[~is_test] == "val")
    overlap = overlap[overlap].index
    split[overlap] = UNUSED
    tiles.loc[overlap, "reason"] = "overlaps_val"

    train = split[split == "train"].index
    keep = cap_negatives(tiles.loc[train, "instances"] == 0, cfg["max_train_negative_fraction"], seed)
    dropped = keep[~keep].index
    split[dropped] = UNUSED
    tiles.loc[dropped, "reason"] = "negative_cap"
    tiles["split"] = split
    return tiles


def split_cost(tiles: pd.DataFrame, val_fraction: float, unused_weight: float) -> float:
    """How far a split is from the goal: per-class val share vs val_fraction, plus lost instances.

    Sum over classes of |val_c / dev_c - val_fraction| (dev = train + val + unused, i.e. all but
    test), plus unused_weight x the share of dev instances left unused by the overlap purge.
    """
    dev = tiles[tiles["split"] != "test"]
    n_cols = [c for c in dev.columns if str(c).startswith("n_")]
    total = dev[n_cols].sum()
    val = dev.loc[dev["split"] == "val", n_cols].sum()
    share = (val / total.where(total > 0)).dropna()
    lost = dev.loc[dev["reason"] == "overlaps_val", "instances"].sum() / max(dev["instances"].sum(), 1)
    return float((share - val_fraction).abs().sum() + unused_weight * lost)


def best_split(tiles: pd.DataFrame, test_stems: set[str], cfg: dict) -> tuple[pd.DataFrame, int]:
    """Try n_trials seeds (cfg seed, seed + 1, ...) and keep the split with the lowest split_cost."""
    best, best_seed, best_cost = None, None, np.inf
    for seed in range(cfg["seed"], cfg["seed"] + cfg.get("n_trials", 1)):
        candidate = make_splits(tiles, test_stems, cfg, seed)
        cost = split_cost(candidate, cfg["val_fraction"], cfg.get("unused_weight", 1.0))
        if cost < best_cost:
            best, best_seed, best_cost = candidate, seed, cost
    return best, best_seed


def summary(tiles: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Tiles, negatives and instances per class for each split."""
    n_cols = [f"n_{i}" for i in range(len(classes)) if f"n_{i}" in tiles.columns]
    g = tiles.groupby("split")
    out = g[n_cols].sum().rename(columns=lambda c: classes[int(c[2:])])
    out.insert(0, "negatives", g["instances"].apply(lambda s: int((s == 0).sum())))
    out.insert(0, "tiles", g.size())
    out["instances"] = g["instances"].sum()
    return out.reindex([s for s in ["train", "val", "test", UNUSED] if s in out.index])


def write_lists(tiles: pd.DataFrame, out_dir: Path, tiles_dir: Path) -> None:
    """train/val/test.txt with './'-relative image paths, and assignment.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = Path(*[".."] * len(out_dir.relative_to(PROJECT_ROOT).parts)) / tiles_dir.relative_to(PROJECT_ROOT)
    for name in ["train", "val", "test"]:
        paths = sorted(tiles.loc[tiles["split"] == name, "image_path"])
        lines = ["./" + (rel / p).as_posix() for p in paths]
        (out_dir / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cols = ["city", "site", "block", "split", "reason", "instances"]
    tiles[cols].sort_index().to_csv(out_dir / "assignment.csv")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", default=str(TILES_DIR))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(SPLITS_DIR))
    parser.add_argument("--dry-run", action="store_true", help="print the summary without writing")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tiles_dir = Path(args.tiles).resolve()
    classes = load_classes()
    index = pd.read_csv(tiles_dir / "index.csv", dtype={"flight_date": str, "site": str})
    labels = label_table(tiles_dir / "labels", index, classes)
    labels = labels[~labels["tile"].isin(load_excluded())]
    tiles, seed = best_split(tile_table(labels, index), split_stems(DEFAULT_METADATA, TEST), cfg)
    print(f"Best of {cfg.get('n_trials', 1)} trials: seed {seed}\n")

    print(summary(tiles, classes).to_string())
    by_site = tiles[tiles["split"] != UNUSED].pivot_table(
        index=["city", "site"], columns="split", values="instances", aggfunc="sum", fill_value=0)
    print("\nInstances by site:\n" + by_site.to_string())
    if not args.dry_run:
        write_lists(tiles, Path(args.out).resolve(), tiles_dir)
        print(f"\nWritten {Path(args.out).resolve().relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
