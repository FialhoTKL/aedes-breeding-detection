"""Annotation workflow: sample tile batches for LabelImg, collect and validate YOLO labels, statistics.

Labels live in data/tiles/labels/{prefix}/{tile}.txt, mirroring data/tiles/images/ (Ultralytics
layout). An empty .txt is a reviewed negative; a tile without .txt has not been reviewed.

Pre-annotation (`prelabel`): a trained model writes its boxes as .txt into a batch, so LabelImg opens
them for correction. Each file's timestamp and hash go to batches/<name>/prelabels.csv; `collect`
treats a pre-label that was never saved in LabelImg as not reviewed, so raw predictions never reach
data/tiles/labels. Test-city batches are never pre-labelled (their labels stay independent of the
model).
"""

import argparse
import hashlib
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from aedes.classes import CLASSES_FILE, PROJECT_ROOT, active_class_ids, load_classes
from aedes.quality import load_excluded
from aedes.resample import DEFAULT_METADATA, TEST, split_stems
from aedes.tiling import parse_tile_name

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "annotation.yaml"
PREPROCESS_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"
TILES_DIR = PROJECT_ROOT / "data" / "tiles"
LABELIMG_EXE = PROJECT_ROOT / ".venv-labelimg" / "Scripts" / "labelImg.exe"
PRELABELS_FILE = "prelabels.csv"
EPS = 1e-6


class LabelError(ValueError):
    pass


def parse_label_text(text: str, n_classes: int) -> list[tuple[int, float, float, float, float]]:
    """Parse and validate a YOLO label file: `class xc yc w h` per line, normalised to [0, 1]."""
    boxes = []
    for i, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise LabelError(f"line {i}: expected 5 values, got {len(parts)}")
        try:
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
        except ValueError as e:
            raise LabelError(f"line {i}: {e}") from None
        if not 0 <= cls < n_classes:
            raise LabelError(f"line {i}: class id {cls} outside 0..{n_classes - 1}")
        if not (w > 0 and h > 0):
            raise LabelError(f"line {i}: non-positive box size")
        if xc - w / 2 < -EPS or xc + w / 2 > 1 + EPS or yc - h / 2 < -EPS or yc + h / 2 > 1 + EPS:
            raise LabelError(f"line {i}: box outside the image")
        boxes.append((cls, xc, yc, w, h))
    return boxes


def label_path_for(tile: str, labels_dir: Path = TILES_DIR / "labels") -> Path:
    prefix = parse_tile_name(tile)["prefix"]
    return labels_dir / prefix / f"{Path(tile).stem}.txt"


# --- Sampling -------------------------------------------------------------------------------------


def builtup_score(bgr: np.ndarray, exg_threshold: int, tolerance: int) -> float:
    """Fraction of image pixels that are not vegetation (excess green) nor background."""
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    background = ((bgr >= 255 - tolerance).all(axis=2)) | ((bgr <= tolerance).all(axis=2))
    vegetation = (2 * g - r - b) > exg_threshold
    image = ~background
    if not image.any():
        return 0.0
    return float((image & ~vegetation).sum() / image.sum())


def _score_file(path: str, size: int, exg: int, tol: int) -> float:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return builtup_score(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), exg, tol)


def compute_scores(index: pd.DataFrame, tiles_dir: Path, cfg: dict, tolerance: int) -> pd.Series:
    """Built-up score per tile, cached in tiles_dir/scores.csv."""
    cache = tiles_dir / "scores.csv"
    scores = pd.read_csv(cache, index_col="tile")["score"] if cache.exists() else pd.Series(dtype=float)
    missing = index.loc[~index["tile"].isin(scores.index)]
    if len(missing):
        fn = partial(_score_file, size=cfg["score_size"], exg=cfg["vegetation_exg"], tol=tolerance)
        paths = [str(tiles_dir / p) for p in missing["image_path"]]
        with ProcessPoolExecutor() as pool:
            new = pd.Series(list(pool.map(fn, paths, chunksize=32)), index=missing["tile"].values)
        scores = pd.concat([scores, new])
        scores.rename_axis("tile").rename("score").to_csv(cache)
    return scores


def site_quotas(counts: pd.Series, n: int, min_per_site: int) -> pd.Series:
    """Split n tiles across sites proportionally to sqrt(count), with a floor and capped by count."""
    weights = np.sqrt(counts.astype(float))
    quotas = np.maximum(np.round(n * weights / weights.sum()), min_per_site)
    quotas = np.minimum(quotas, counts).astype(int)
    # Hand the remainder (or excess) to/from the largest sites that still have room
    diff = n - quotas.sum()
    order = counts.sort_values(ascending=False).index
    while diff != 0:
        changed = False
        for site in order:
            if diff > 0 and quotas[site] < counts[site]:
                quotas[site] += 1
                diff -= 1
                changed = True
            elif diff < 0 and quotas[site] > min(min_per_site, counts[site]):
                quotas[site] -= 1
                diff += 1
                changed = True
            if diff == 0:
                break
        if not changed:
            break
    return quotas


def sample_tiles(
    candidates: pd.DataFrame, scores: pd.Series, n: int, cfg: dict, seed: int
) -> pd.DataFrame:
    """Stratified (per city-site) sampling weighted by built-up score, without replacement."""
    rng = np.random.default_rng(seed)
    prefix = candidates["city"] + "-" + candidates["site"].astype(str)
    quotas = site_quotas(prefix.value_counts(), min(n, len(candidates)), cfg["min_per_site"])
    picked = []
    for site, k in quotas.items():
        group = candidates[prefix == site]
        if k == 0:
            continue
        w = cfg["base_weight"] + scores.reindex(group["tile"]).fillna(0).to_numpy()
        idx = rng.choice(len(group), size=k, replace=False, p=w / w.sum())
        picked.append(group.iloc[np.sort(idx)])
    return pd.concat(picked).sort_values("tile").reset_index(drop=True)


def from_rasters(index: pd.DataFrame, stems: set[str]) -> pd.Series:
    """True for index rows cut from one of the rasters (safe stems, e.g. from split_stems)."""
    return index["source_raster"].map(lambda f: Path(f).stem in stems)


def reserved_tiles(tiles_dir: Path) -> set[str]:
    """Tiles already labelled or already placed in a batch."""
    names = {p.stem + ".png" for p in (tiles_dir / "labels").rglob("*.txt")}
    names |= {p.name for p in (tiles_dir / "batches").glob("*/images/*.png")}
    return names


def make_batch(batch: pd.DataFrame, tiles_dir: Path, name: str) -> Path:
    """Copy the sampled tiles to batches/<name>/images and prepare the labels folder."""
    root = tiles_dir / "batches" / name
    if root.exists():
        raise FileExistsError(f"Batch already exists: {root}")
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for row in batch.itertuples():
        shutil.copy2(tiles_dir / row.image_path, root / "images" / row.tile)
    shutil.copy2(CLASSES_FILE, root / "labels" / "classes.txt")
    batch.to_csv(root / "batch.csv", index=False)
    return root


# --- Pre-annotation -------------------------------------------------------------------------------


def yolo_lines(cls, xyxyn) -> str:
    """YOLO label text from class ids and normalised corner boxes (clipped to the image)."""
    boxes = np.clip(np.asarray(xyxyn, dtype=float).reshape(-1, 4), 0.0, 1.0)
    lines = []
    for c, (x0, y0, x1, y1) in zip(np.asarray(cls).reshape(-1), boxes):
        w, h = x1 - x0, y1 - y0
        if w > 0 and h > 0:
            lines.append(f"{int(c)} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def write_prelabels(batch_dir: Path, predictions, n_classes: int) -> pd.DataFrame:
    """Write predicted boxes as LabelImg .txt files and the prelabels.csv manifest.

    predictions: iterable of (tile file name, class ids, xyxyn boxes). Tiles that already have a .txt
    (labelled by hand) are left untouched; tiles without boxes get no file, as before (the annotator
    saves them as negatives). Raises if the batch was already pre-labelled.
    """
    manifest_path = batch_dir / PRELABELS_FILE
    if manifest_path.exists():
        raise FileExistsError(f"Batch already pre-labelled: {manifest_path}")
    rows = []
    for tile, cls, xyxyn in predictions:
        dst = batch_dir / "labels" / f"{Path(tile).stem}.txt"
        row = {"tile": tile, "n_pred": 0, "mtime_ns": pd.NA, "sha1": ""}
        if dst.exists():
            row["status"] = "existing"
        else:
            text = yolo_lines(cls, xyxyn)
            parse_label_text(text, n_classes)  # never write a file collect would reject
            row["n_pred"] = len(text.splitlines())
            if text:
                dst.write_text(text, encoding="utf-8")
                row.update(mtime_ns=dst.stat().st_mtime_ns, sha1=_sha1(dst))
            row["status"] = "prelabelled" if text else "empty"
        rows.append(row)
    manifest = pd.DataFrame(rows, columns=["tile", "status", "n_pred", "mtime_ns", "sha1"])
    manifest.to_csv(manifest_path, index=False)
    return manifest


def unsaved_prelabels(batch_dir: Path) -> set[str]:
    """Tiles whose pre-label .txt is still exactly as written (never saved in LabelImg)."""
    manifest_path = batch_dir / PRELABELS_FILE
    if not manifest_path.exists():
        return set()
    manifest = pd.read_csv(manifest_path, dtype={"sha1": str, "mtime_ns": str})  # str: float loses ns
    unsaved = set()
    for row in manifest[manifest["status"] == "prelabelled"].itertuples():
        path = batch_dir / "labels" / f"{Path(row.tile).stem}.txt"
        if path.exists() and path.stat().st_mtime_ns == int(row.mtime_ns) and _sha1(path) == row.sha1:
            unsaved.add(row.tile)
    return unsaved


def predict_tiles(paths: list[Path], cfg: dict):
    """Yield (tile name, class ids, xyxyn) for each image with an Ultralytics model."""
    from ultralytics import YOLO  # heavy import, only when pre-labelling

    model = YOLO(cfg["model"])
    results = model.predict(source=[str(p) for p in paths], stream=True, verbose=False,
                            imgsz=cfg["imgsz"], conf=cfg["conf"], iou=cfg["iou"],
                            agnostic_nms=cfg["agnostic_nms"], half=cfg["half"],
                            device=cfg["device"], batch=cfg["batch"], classes=active_class_ids())
    for r in results:
        yield Path(r.path).name, r.boxes.cls.cpu().numpy(), r.boxes.xyxyn.cpu().numpy()


# --- Collect and statistics -----------------------------------------------------------------------


def collect_batch(batch_dir: Path, labels_dir: Path, classes: list[str]) -> dict:
    """Validate a batch's labels and copy them into labels_dir. Raises on any invalid file.

    Pre-labels never saved in LabelImg count as pending, not reviewed.
    """
    saved_classes = batch_dir / "labels" / "classes.txt"
    if saved_classes.exists() and load_classes(saved_classes)[: len(classes)] != classes:
        raise LabelError(f"{saved_classes} has a different class order than data/classes.txt")
    tiles = sorted(p.name for p in (batch_dir / "images").glob("*.png"))
    unsaved = unsaved_prelabels(batch_dir)
    errors, done = [], []
    for tile in tiles:
        src = batch_dir / "labels" / f"{Path(tile).stem}.txt"
        if not src.exists() or tile in unsaved:
            continue
        try:
            parse_label_text(src.read_text(encoding="utf-8"), len(classes))
        except LabelError as e:
            errors.append(f"{src.name}: {e}")
            continue
        done.append((src, label_path_for(tile, labels_dir)))
    if errors:
        raise LabelError("Invalid labels, nothing copied:\n" + "\n".join(errors))
    for src, dst in done:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return {"tiles": len(tiles), "reviewed": len(done), "pending": len(tiles) - len(done),
            "unsaved_prelabels": len(unsaved & set(tiles))}


def label_table(labels_dir: Path, index: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """One row per box (negatives as a row with class_id = -1), joined with the tile's city/site."""
    rows = []
    for path in sorted(labels_dir.rglob("*.txt")):
        tile = path.stem + ".png"
        boxes = parse_label_text(path.read_text(encoding="utf-8"), len(classes))
        rows += [{"tile": tile, "class_id": c, "w": w, "h": h} for c, _, _, w, h in boxes]
        if not boxes:
            rows.append({"tile": tile, "class_id": -1, "w": np.nan, "h": np.nan})
    table = pd.DataFrame(rows, columns=["tile", "class_id", "w", "h"])
    table = table.merge(index[["tile", "city", "site", "width"]], on="tile", how="left")
    names = dict(enumerate(classes)) | {-1: "negative"}
    table["class_name"] = table["class_id"].map(names)
    return table


def summarize(table: pd.DataFrame) -> dict[str, pd.DataFrame | float]:
    boxes = table[table["class_id"] >= 0]
    per_tile = table.groupby("tile")["class_id"].max()
    return {
        "instances_by_class_city": pd.crosstab(boxes["class_name"], boxes["city"], margins=True,
                                               margins_name="total"),
        "reviewed_tiles": len(per_tile),
        "negative_fraction": float((per_tile < 0).mean()) if len(per_tile) else 0.0,
        "median_box_px": (boxes.assign(side=np.sqrt(boxes["w"] * boxes["h"]) * boxes["width"])
                          .groupby("class_name")["side"].median().round(1)),
    }


# --- CLI ------------------------------------------------------------------------------------------


def _load_yaml(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cmd_sample(args) -> None:
    cfg = _load_yaml(args.config)
    tolerance = _load_yaml(PREPROCESS_CONFIG)["background_tolerance"]
    tiles_dir = Path(args.tiles)
    index = pd.read_csv(tiles_dir / "index.csv", dtype={"flight_date": str, "site": str})
    skip = reserved_tiles(tiles_dir) | load_excluded()  # already in a batch, or failed quality screening
    test = from_rasters(index, split_stems(DEFAULT_METADATA, TEST))
    # Test-city tiles go only into batches of their own (--test), never mixed with training batches
    candidates = index[~index["tile"].isin(skip) & (test if args.test else ~test)]
    scores = compute_scores(index, tiles_dir, cfg, tolerance)
    n = args.n or cfg["batch_size"]
    batch = sample_tiles(candidates, scores, n, cfg, args.seed if args.seed is not None else cfg["seed"])
    root = make_batch(batch.assign(score=scores.reindex(batch["tile"]).values), tiles_dir, args.name)
    print(batch.groupby(["city", "site"]).size().to_string())
    print(f"\n{len(batch)} tiles in {root}\nOpen in LabelImg:")
    print(f'"{LABELIMG_EXE}" "{root / "images"}" "{CLASSES_FILE}" "{root / "labels"}"')


def cmd_prelabel(args) -> None:
    cfg = _load_yaml(args.config)["prelabel"]
    if args.model:
        cfg["model"] = args.model
    if args.conf is not None:
        cfg["conf"] = args.conf
    model = Path(cfg["model"])
    cfg["model"] = str(model if model.is_absolute() else PROJECT_ROOT / model)
    batch_dir = Path(args.tiles) / "batches" / args.name
    batch = pd.read_csv(batch_dir / "batch.csv", dtype={"flight_date": str, "site": str})
    if from_rasters(batch, split_stems(DEFAULT_METADATA, TEST)).any():
        sys.exit(f"{args.name} has test-city tiles; test labels must not come from the model")
    paths = sorted((batch_dir / "images").glob("*.png"))
    classes = load_classes()
    manifest = write_prelabels(batch_dir, predict_tiles(paths, cfg), len(classes))
    print(manifest["status"].value_counts().to_string())
    print(f"\n{int(manifest['n_pred'].sum())} boxes (conf >= {cfg['conf']}) in "
          f"{int((manifest['status'] == 'prelabelled').sum())} of {len(manifest)} tiles. "
          "Save every image in LabelImg (Ctrl+S) after checking it, also when the boxes are right;\n"
          "unsaved pre-labels are not collected.\nOpen in LabelImg:")
    print(f'"{LABELIMG_EXE}" "{batch_dir / "images"}" "{CLASSES_FILE}" "{batch_dir / "labels"}"')


def cmd_collect(args) -> None:
    tiles_dir = Path(args.tiles)
    result = collect_batch(tiles_dir / "batches" / args.name, tiles_dir / "labels", load_classes())
    print(f"{args.name}: {result['reviewed']} of {result['tiles']} tiles reviewed and copied, "
          f"{result['pending']} pending")
    if result["unsaved_prelabels"]:
        print(f"{result['unsaved_prelabels']} pending tiles still have the model's pre-label "
              "unsaved (open them in LabelImg, check and save)")


def cmd_check(args) -> None:
    tiles_dir = Path(args.tiles)
    index = pd.read_csv(tiles_dir / "index.csv", dtype={"flight_date": str, "site": str})
    try:
        table = label_table(tiles_dir / "labels", index, load_classes())
    except LabelError as e:
        sys.exit(f"Invalid label: {e}")
    excluded = load_excluded()
    reviewed = set(table["tile"])
    dropped = reviewed & excluded
    if dropped:
        print(f"{len(dropped)} reviewed tiles failed quality screening (data/excluded_tiles.csv) "
              "and are left out of the counts below")
        table = table[~table["tile"].isin(excluded)]
    test_stems = split_stems(DEFAULT_METADATA, TEST)
    test_tiles = set(index.loc[from_rasters(index, test_stems), "tile"])
    n_test = len(set(table["tile"]) & test_tiles)
    if n_test:
        print(f"{n_test} reviewed tiles belong to the test city ({', '.join(sorted(test_stems))}); "
              "they are counted below but never used for training")
    s = summarize(table)
    print(f"Reviewed tiles: {s['reviewed_tiles']}  |  negatives: {s['negative_fraction']:.1%}")
    print("\nInstances by class and city:\n" + s["instances_by_class_city"].to_string())
    print("\nMedian box side (px):\n" + s["median_box_px"].to_string())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", default=str(TILES_DIR))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="create a batch of tiles to annotate")
    p.add_argument("--name", required=True, help="batch name, e.g. batch_01")
    p.add_argument("--n", type=int, help="overrides batch_size")
    p.add_argument("--seed", type=int)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--test", action="store_true",
                   help="sample only tiles of the test city (split = test in metadata.csv)")
    p.set_defaults(func=cmd_sample)
    p = sub.add_parser("prelabel", help="write model predictions into a batch for correction")
    p.add_argument("--name", required=True)
    p.add_argument("--model", help="overrides prelabel.model in the config")
    p.add_argument("--conf", type=float, help="overrides prelabel.conf")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.set_defaults(func=cmd_prelabel)
    p = sub.add_parser("collect", help="validate a batch and copy its labels to data/tiles/labels")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_collect)
    p = sub.add_parser("check", help="validate all labels and print statistics")
    p.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
