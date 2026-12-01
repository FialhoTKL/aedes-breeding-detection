"""Model and pipeline evaluation (Phase 6).

`model`: per-class precision, recall, F1, mAP@50 and mAP@50-95 of a weights file, also by band of
original GSD (2-4, 4-7, 7-10 cm) and by city, with instance counts per class and city and a bootstrap
95% interval of mAP@50 (tiles resampled with replacement). The model predicts each tile once; every
prediction is matched to the labels as in Ultralytics' validator (greedy by confidence, 10 IoU
thresholds), so any subset of tiles can be scored without predicting again.

Evaluation sets:
- heldout (default): reviewed tiles of the development cities lying in spatial blocks (same block size
  as the splits) that contain no tile the model was trained on (--train-list, the train.txt used to
  train it). Fair for a model trained on older splits, and as large as possible.
- val: data/splits/val.txt, still restricted to blocks without training tiles of the model.
- test: the test city (Indiana). Only once per model version; it needs --final-test, and
  outputs/eval/test_log.csv refuses a second run for the same weights file unless --force.

`pipeline`: windows per second and time per km² of aedes.inference on CPU and GPU, with and without
SAHI, on a part of a raster (--max-windows). Time per km² = seconds per window x windows per km² of
imaged area (one window step = (tile x (1 - overlap) x GSD)²).
"""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from aedes.annotations import TILES_DIR, from_rasters
from aedes.classes import PROJECT_ROOT, active_class_ids, load_classes
from aedes.quality import load_excluded
from aedes.resample import DEFAULT_METADATA, TEST, safe_stem, split_stems
from aedes.splits import SPLITS_DIR, assign_blocks

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "evaluate.yaml"
EVAL_DIR = PROJECT_ROOT / "outputs" / "eval"
IOUV = np.linspace(0.5, 0.95, 10)


# --- Tile sets ------------------------------------------------------------------------------------


def read_list(path: str | Path) -> list[str]:
    """Tile file names of an Ultralytics image list."""
    return [Path(line.strip()).name for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def heldout_tiles(index: pd.DataFrame, candidates: set[str], train: set[str], block_px: int) -> list[str]:
    """Candidate tiles whose spatial block (raster + block) holds no training tile."""
    idx = index.set_index("tile")
    blocks = assign_blocks(idx, block_px)
    train_blocks = set(blocks.reindex(sorted(train)).dropna())
    return sorted(t for t in candidates if t in blocks.index and blocks[t] not in train_blocks and t not in train)


def gsd_band(gsd_cm: float, edges: list[float]) -> str:
    """Band label for an original GSD, e.g. '2-4 cm' (values below the first edge go to the first band)."""
    for lo, hi in zip(edges[:-1], edges[1:]):
        if gsd_cm < hi:
            return f"{lo:g}-{hi:g} cm"
    return f">{edges[-1]:g} cm"


def tile_info(index: pd.DataFrame, tiles: list[str], metadata: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    """City, original GSD and GSD band of each tile (from its source raster in metadata.csv)."""
    gsd = dict(zip(metadata["raster_file"].map(safe_stem), metadata["gsd_original_cm"]))
    info = index.set_index("tile").loc[tiles, ["city", "site", "source_raster"]].copy()
    info["gsd_cm"] = info["source_raster"].map(lambda f: gsd.get(Path(f).stem, np.nan))
    info["gsd_band"] = info["gsd_cm"].map(lambda g: gsd_band(g, edges))
    return info


# --- Matching and metrics -------------------------------------------------------------------------


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (M, 4) and (N, 4) xyxy boxes."""
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(gt_cls, gt_box, pred_cls, pred_box, pred_conf) -> np.ndarray:
    """(N, 10) bool: prediction is a true positive at each IoU threshold (Ultralytics' greedy matching)."""
    order = np.argsort(-np.asarray(pred_conf), kind="stable")
    correct = np.zeros((len(pred_cls), len(IOUV)), bool)
    if not len(gt_cls) or not len(pred_cls):
        return correct
    iou = box_iou(np.asarray(gt_box, float), np.asarray(pred_box, float)[order])
    iou = iou * (np.asarray(gt_cls)[:, None] == np.asarray(pred_cls)[order][None, :])
    matched = np.zeros((len(gt_cls), len(IOUV)), bool)
    for j in np.flatnonzero((iou >= IOUV.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        hit = available[k, range(len(IOUV))] >= IOUV
        correct[order[j]] = hit
        matched[k, range(len(IOUV))] |= hit
    return correct


def read_labels(label_path: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Classes and xyxy pixel boxes of a YOLO label file (missing file = no objects)."""
    if not label_path.exists():
        return np.zeros(0, int), np.zeros((0, 4))
    rows = [list(map(float, ln.split())) for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array(rows)
    xy = np.column_stack([a[:, 1] - a[:, 3] / 2, a[:, 2] - a[:, 4] / 2, a[:, 1] + a[:, 3] / 2, a[:, 2] + a[:, 4] / 2])
    return a[:, 0].astype(int), xy * size


def metrics_table(records: list[dict], names: list[str]) -> pd.DataFrame:
    """Per-class instances, precision, recall, F1, mAP@50, mAP@50-95 and an 'all' row (mean of classes)."""
    from ultralytics.utils.metrics import ap_per_class

    target = np.concatenate([r["target_cls"] for r in records]) if records else np.zeros(0)
    rows = {c: {"instances": int((target == i).sum())} for i, c in enumerate(names)}
    tp = np.concatenate([r["tp"] for r in records]) if records else np.zeros((0, len(IOUV)), bool)
    if len(target) and len(tp):
        conf = np.concatenate([r["conf"] for r in records])
        pcls = np.concatenate([r["pred_cls"] for r in records])
        _, _, p, r, f1, ap, ucls, *_ = ap_per_class(tp, conf, pcls, target)
        for k, c in enumerate(ucls):
            rows[names[c]].update(precision=p[k], recall=r[k], f1=f1[k], map50=ap[k, 0], map50_95=ap[k].mean())
    table = pd.DataFrame.from_dict(rows, orient="index")
    for col in ["precision", "recall", "f1", "map50", "map50_95"]:
        if col not in table:
            table[col] = np.nan
        table.loc[table["instances"] > 0, col] = table.loc[table["instances"] > 0, col].fillna(0.0)
    table = table.astype(float)
    present = table[table["instances"] > 0]
    table.loc["all"] = present.mean(numeric_only=True)
    table.loc["all", "instances"] = int(table["instances"].iloc[:-1].sum())
    return table.astype({"instances": int})


def bootstrap_map50(records: list[dict], names: list[str], n: int, seed: int) -> pd.DataFrame:
    """2.5% and 97.5% percentiles of mAP@50 per class and overall, resampling tiles with replacement."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        sample = [records[i] for i in rng.integers(0, len(records), len(records))]
        draws.append(metrics_table(sample, names)["map50"])
    d = pd.DataFrame(draws)
    return pd.DataFrame({"map50_ci_low": d.quantile(0.025), "map50_ci_high": d.quantile(0.975)})


def predict_records(weights: str, images: list[Path], labels: list[Path], cfg: dict,
                    classes: list[int] | None = None) -> list[dict]:
    """Predict every image once and match its predictions to its labels (only `classes`, if given)."""
    from ultralytics import YOLO

    model = YOLO(weights)
    size = cfg["imgsz"]
    records = []
    results = model.predict([str(p) for p in images], stream=True, verbose=False, imgsz=size, conf=cfg["conf"],
                            iou=cfg["iou"], max_det=cfg["max_det"], quantize=16 if cfg["half"] else None,
                            device=cfg["device"], batch=cfg["batch"], classes=classes)
    for img, lab, r in zip(images, labels, results):
        gcls, gbox = read_labels(lab, size)
        if classes is not None:  # labels of inactive classes are not objects for this model
            keep = np.isin(gcls, classes)
            gcls, gbox = gcls[keep], gbox[keep]
        b = r.boxes
        pcls, pbox, pconf = b.cls.cpu().numpy().astype(int), b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
        records.append({"tile": img.name, "tp": match(gcls, gbox, pcls, pbox, pconf), "conf": pconf,
                        "pred_cls": pcls, "target_cls": gcls})
    return records


# --- Commands -------------------------------------------------------------------------------------


def _sha1(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def guard_test(weights: Path, log: Path, force: bool) -> None:
    """Refuse a second test-city evaluation of the same weights file (one final test per model version)."""
    digest = _sha1(weights)
    if log.exists() and digest in set(pd.read_csv(log)["sha1"]) and not force:
        raise SystemExit(f"{weights} was already evaluated on the test city ({log}); the final test runs once "
                         "per model version. Use --force only if you really mean to repeat it.")
    log.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{"date": datetime.now().isoformat(timespec="seconds"), "weights": str(weights),
                         "sha1": digest}])
    row.to_csv(log, mode="a", header=not log.exists(), index=False)


def cmd_model(args) -> None:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tiles_dir = Path(args.tiles)
    names = load_classes()
    active = active_class_ids()
    rows = [names[i] for i in active] + ["all"]
    index = pd.read_csv(tiles_dir / "index.csv", dtype={"flight_date": str, "site": str})
    metadata = pd.read_csv(DEFAULT_METADATA, dtype={"site": str})
    reviewed = {p.stem + ".png" for p in (tiles_dir / "labels").rglob("*.txt")} - load_excluded()
    is_test = from_rasters(index, split_stems(DEFAULT_METADATA, TEST))
    test_tiles = set(index.loc[is_test, "tile"])
    train = set().union(*(read_list(t) for t in args.train_list)) if args.train_list else set()
    block_px = yaml.safe_load((PROJECT_ROOT / "configs" / "splits.yaml").read_text(encoding="utf-8"))["block_size_px"]

    if args.split == "test":
        if not args.final_test:
            raise SystemExit("The test city is evaluated once per model version: add --final-test to confirm.")
        guard_test(Path(args.weights), EVAL_DIR / "test_log.csv", args.force)
        tiles = sorted(reviewed & test_tiles)
    else:
        pool = reviewed - test_tiles
        if args.split == "val":
            pool &= set(read_list(SPLITS_DIR / "val.txt"))
        tiles = heldout_tiles(index, pool, train, block_px)
    print(f"{args.split}: {len(tiles)} tiles"
          + (f" (blocks without the {len(train)} training tiles of the model)" if args.split != "test" else ""))

    paths = index.set_index("tile").loc[tiles, "image_path"]
    images = [tiles_dir / p for p in paths]
    labels = [tiles_dir / "labels" / Path(p).parent.name / (Path(p).stem + ".txt") for p in paths]
    t0 = time.perf_counter()
    records = predict_records(args.weights, images, labels, cfg["predict"], active)
    print(f"predicted in {time.perf_counter() - t0:.1f} s")

    info = tile_info(index, tiles, metadata, cfg["gsd_bands_cm"])
    by_tile = {r["tile"]: r for r in records}
    out = Path(args.out) / args.name / args.split
    out.mkdir(parents=True, exist_ok=True)

    overall = metrics_table(records, names).join(bootstrap_map50(records, names, cfg["bootstrap"], cfg["seed"]))
    overall = overall.loc[rows]
    overall.round(4).to_csv(out / "metrics_by_class.csv", index_label="class")
    groups = {}
    for col in ["gsd_band", "city"]:
        parts = []
        for key, sub in info.groupby(col):
            t = metrics_table([by_tile[x] for x in sub.index], names).loc[rows]
            parts.append(t.assign(**{col: key, "tiles": len(sub)}).reset_index(names="class"))
        groups[col] = pd.concat(parts)
        groups[col].round(4).to_csv(out / f"metrics_by_{col}.csv", index=False)
    inst = pd.crosstab(
        pd.Series(np.concatenate([[names[c] for c in by_tile[t]["target_cls"]] for t in tiles] or [[]]), name="class"),
        pd.Series(np.concatenate([[info.loc[t, "city"]] * len(by_tile[t]["target_cls"]) for t in tiles] or [[]]),
                  name="city"), margins=True, margins_name="total")
    inst.to_csv(out / "instances_by_class_city.csv")
    summary = {"weights": str(args.weights), "sha1": _sha1(Path(args.weights)), "split": args.split,
               "tiles": len(tiles), "train_list": args.train_list, "config": cfg,
               "created": datetime.now().isoformat(timespec="seconds")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    show = ["instances", "precision", "recall", "f1", "map50", "map50_ci_low", "map50_ci_high", "map50_95"]
    print("\nBy class:\n" + overall[show].round(3).to_string())
    for col, g in groups.items():
        pv = g[g["class"] == "all"].set_index(col)[["tiles", "instances", "recall", "map50", "map50_95"]]
        print(f"\nBy {col} (mean over classes present):\n" + pv.round(3).to_string())
    print("\nInstances by class and city:\n" + inst.to_string())
    print(f"\nWritten {out}")


def cmd_pipeline(args) -> None:
    from aedes.inference import Predictor, detect, load_config

    cfg0 = load_config()
    if args.model:
        cfg0["model"] = args.model
    step_m = cfg0["tile_size"] * (1 - cfg0["overlap"]) * cfg0["gsd_m"]
    windows_per_km2 = 1e6 / step_m ** 2
    rows = []
    for device in args.devices:
        for sahi in (False, True):
            cfg = dict(cfg0, device=device, sahi=sahi, half=cfg0["half"] and device != "cpu")
            limit = args.max_windows if device != "cpu" else args.max_windows_cpu
            if sahi:
                limit = max(1, limit // 4)
            predictor = Predictor(cfg)
            det, grid, stats = detect(args.input, cfg, predictor, max_windows=limit)
            wps = stats["windows_predicted"] / stats["seconds"]
            rows.append({"device": "GPU" if device != "cpu" else "CPU", "sahi": sahi,
                         "windows": stats["windows_predicted"], "seconds": round(stats["seconds"], 2),
                         "windows_per_s": round(wps, 2), "seconds_per_km2": round(windows_per_km2 / wps, 1),
                         "detections_per_window": round(stats["detections"] / max(stats["windows_predicted"], 1), 2)})
            print(rows[-1])
    table = pd.DataFrame(rows)
    out = Path(args.out) / "pipeline"
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.input).stem
    table.to_csv(out / f"timing_{name}.csv", index=False)
    print(f"\nwindows per km² of imaged area: {windows_per_km2:.0f}\n" + table.to_string(index=False))
    print(f"\nWritten {out / f'timing_{name}.csv'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(EVAL_DIR))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("model", help="per-class metrics, by GSD band and by city")
    p.add_argument("--weights", default=str(PROJECT_ROOT / "weights" / "best.pt"))
    p.add_argument("--train-list", nargs="+",
                   help="train.txt the model was trained on (tiles in its blocks are left out); several lists = tiles held out from all of them, to compare models on the same tiles")
    p.add_argument("--split", choices=["heldout", "val", "test"], default="heldout")
    p.add_argument("--name", default="model", help="output folder name")
    p.add_argument("--final-test", action="store_true", help="confirm the one-time test-city evaluation")
    p.add_argument("--force", action="store_true", help="repeat a test-city evaluation already logged")
    p.add_argument("--tiles", default=str(TILES_DIR))
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.set_defaults(func=cmd_model)
    p = sub.add_parser("pipeline", help="windows/s and time per km² on CPU and GPU, with and without SAHI")
    p.add_argument("--input", required=True)
    p.add_argument("--model")
    p.add_argument("--devices", nargs="+", default=["0", "cpu"])
    p.add_argument("--max-windows", type=int, default=200, help="windows per GPU run (SAHI: a quarter)")
    p.add_argument("--max-windows-cpu", type=int, default=24, help="windows per CPU run (SAHI: a quarter)")
    p.set_defaults(func=cmd_pipeline)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
