"""YOLO training from configs/train.yaml, with per-class validation metrics at the end.

Relative paths in the config (data, model, project) are resolved against the project root, so the
command works from any folder. Command-line options override the config. After training, best.pt
is validated on the val split and per-class precision, recall, F1, mAP@50 and mAP@50-95 are printed
and saved as val_per_class.csv in the run folder. Weights stay in runs/ (not versioned).
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd
import yaml

from aedes.classes import PROJECT_ROOT, active_class_ids

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "train.yaml"
PATH_KEYS = ("data", "model", "project")


def resolve_paths(cfg: dict, root: Path = PROJECT_ROOT) -> dict:
    """Make data/model/project absolute when they point inside the project.

    A model given by name only (e.g. 'yolo26s.pt' with no such file in the project) is left as is,
    so Ultralytics can fetch it; 'project' is always resolved (it is created by the run).
    """
    out = dict(cfg)
    for key in PATH_KEYS:
        if key not in out or out[key] is None:
            continue
        p = Path(out[key])
        if p.is_absolute():
            continue
        candidate = root / p
        if key == "project" or candidate.exists():
            out[key] = str(candidate)
    return out


def build_train_args(cfg: dict, overrides: dict, root: Path = PROJECT_ROOT) -> dict:
    """Config merged with the non-None command-line overrides, with paths resolved."""
    merged = {**cfg, **{k: v for k, v in overrides.items() if v is not None}}
    return resolve_paths(merged, root)


def save_split_lists(data_yaml: str | Path, run_dir: Path) -> list[Path]:
    """Copy the train/val image lists of the dataset yaml into run_dir/splits (for later evaluation)."""
    data_yaml = Path(data_yaml)
    ds = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    out = run_dir / "splits"
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for key in ("train", "val"):
        entries = ds[key] if isinstance(ds[key], list) else [ds[key]]
        for k, entry in enumerate(entries):
            src = Path(entry) if Path(entry).is_absolute() else (data_yaml.parent / entry).resolve()
            name = f"{key}.txt" if k == 0 else f"{key}_{src.stem}.txt"  # first list = project tiles
            if src.suffix == ".txt" and src.exists():
                saved.append(Path(shutil.copy2(src, out / name)))
    return saved


def per_class_table(names: dict[int, str], p, r, ap50, ap, class_index) -> pd.DataFrame:
    """Per-class metrics from Ultralytics arrays (one entry per class present in the val set)."""
    rows = []
    for i, c in enumerate(class_index):
        f1 = 2 * p[i] * r[i] / (p[i] + r[i]) if (p[i] + r[i]) > 0 else 0.0
        rows.append({"class": names[int(c)], "precision": p[i], "recall": r[i], "f1": f1,
                     "map50": ap50[i], "map50_95": ap[i]})
    table = pd.DataFrame(rows).set_index("class")
    table.loc["all"] = table.mean()
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--model")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--name", help="run folder name inside project")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, help="overrides seed (to measure run-to-run variance)")
    args = parser.parse_args(argv)

    from ultralytics import YOLO  # heavy import, only when training

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    overrides = {k: getattr(args, k) for k in ("model", "epochs", "batch", "imgsz", "name", "device", "seed")}
    train_args = build_train_args(cfg, overrides)
    if "classes" not in train_args:  # configs/classes.yaml: inactive classes become background
        train_args["classes"] = active_class_ids()
    model_path = train_args.pop("model")
    print("Training with:", train_args | {"model": model_path})

    model = YOLO(model_path)
    model.train(**train_args)
    run_dir = Path(model.trainer.save_dir)
    save_split_lists(train_args["data"], run_dir)  # evaluate.py needs the tiles this model was trained on

    best = YOLO(run_dir / "weights" / "best.pt")
    metrics = best.val(data=train_args["data"], split="val", imgsz=train_args.get("imgsz", 1024),
                       batch=train_args.get("batch", 8), device=train_args.get("device"),
                       classes=train_args.get("classes"),
                       project=str(run_dir), name="val_best", exist_ok=True)
    box = metrics.box
    table = per_class_table(best.names, box.p, box.r, box.ap50, box.ap, box.ap_class_index)
    table.round(4).to_csv(run_dir / "val_per_class.csv")
    print("\nValidation (best.pt), per class:\n" + table.round(3).to_string())
    print(f"\nRun folder: {run_dir}")


if __name__ == "__main__":
    main()
