from pathlib import Path

import numpy as np
import yaml

from aedes.classes import PROJECT_ROOT
from aedes.train import build_train_args, per_class_table, resolve_paths, save_split_lists


def test_resolve_paths(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "dataset.yaml").write_text("x: 1")
    cfg = {"data": "configs/dataset.yaml", "model": "yolo26s.pt", "project": "runs/train", "epochs": 3}
    out = resolve_paths(cfg, tmp_path)
    assert out["data"] == str(tmp_path / "configs" / "dataset.yaml")
    assert out["model"] == "yolo26s.pt"          # not in the project: left for Ultralytics
    assert out["project"] == str(tmp_path / "runs" / "train")
    assert out["epochs"] == 3


def test_overrides_ignore_none(tmp_path):
    args = build_train_args({"epochs": 150, "batch": 8}, {"epochs": 1, "batch": None}, tmp_path)
    assert args["epochs"] == 1 and args["batch"] == 8


def test_train_config_points_to_project_files():
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "train.yaml").read_text(encoding="utf-8"))
    args = resolve_paths(cfg)
    assert Path(args["data"]).is_file()
    assert args["imgsz"] == 1024                 # same size as the tiles


def test_per_class_table():
    t = per_class_table({0: "pool", 2: "water_tank"}, np.array([0.5, 1.0]), np.array([0.5, 0.0]),
                        np.array([0.6, 0.2]), np.array([0.3, 0.1]), np.array([0, 2]))
    assert list(t.index) == ["pool", "water_tank", "all"]
    assert np.isclose(t.loc["pool", "f1"], 0.5) and t.loc["water_tank", "f1"] == 0.0
    assert np.isclose(t.loc["all", "map50"], 0.4)


def test_save_split_lists(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "train.txt").write_text("./a.png\n")
    (tmp_path / "splits" / "val.txt").write_text("./b.png\n")
    data = tmp_path / "configs" / "dataset.yaml"
    data.write_text("train: ../splits/train.txt\nval: ../splits/val.txt\nnames: {0: pool}\n")
    saved = save_split_lists(data, tmp_path / "run")
    assert sorted(p.name for p in saved) == ["train.txt", "val.txt"]
    assert (tmp_path / "run" / "splits" / "train.txt").read_text() == "./a.png\n"
