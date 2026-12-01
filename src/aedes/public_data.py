"""Conversion and harmonisation of public datasets (Phase 3).

Input: a YOLO export (e.g. Roboflow) with train/valid/test splits, images/ and labels/ folders and a
data.yaml with the class names. Output in data/public/tiles/<name>/ (images/, labels/) plus a list
file data/public/<name>_train.txt for training and a manifest.csv.

- Classes are mapped to the project names (configs/public_data.yaml, class_map) and get the project
  IDs from data/classes.txt; classes without a mapping are dropped.
- Copies of the same source image (Roboflow names: <source>_jpg.rf.<hash>.jpg, possibly with
  colour augmentation, sometimes across its own splits) are kept once.
- Public images have no georeference, so their GSD is unknown. It is estimated from the median side of
  a reference class (water tanks: a 1,000 L tank is ~1.1-1.5 m) compared with the same class in the
  project's labelled 5 cm tiles, and every image is rescaled by that factor. When the rescaled image is
  within `scale_tolerance` of the tile size it is resized to exactly the tile size; otherwise it is
  padded (smaller) or cut into tiles (larger), so the model never sees it at another scale.
- Public images are for training only: validation and test stay on the project's own orthomosaics.
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from aedes.annotations import TILES_DIR, parse_label_text
from aedes.classes import PROJECT_ROOT, load_classes
from aedes.quality import load_excluded
from aedes.tiling import tile_offsets

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "public_data.yaml"
PUBLIC_DIR = PROJECT_ROOT / "data" / "public"
RF_SUFFIX = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.IGNORECASE)
INTERP = {"lanczos": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}


def source_key(image_name: str) -> str:
    """Name of the original image behind a Roboflow export file ('Q1_PNG_jpg.rf.ab12.jpg' -> 'Q1_PNG')."""
    return RF_SUFFIX.sub("", Path(image_name).stem)


def dedupe(images: list[Path]) -> list[Path]:
    """One file per source image; the train split is preferred, then valid, then test."""
    rank = {"train": 0, "valid": 1, "val": 1, "test": 2}
    best: dict[str, Path] = {}
    for p in sorted(images):
        k = source_key(p.name)
        if k not in best or rank.get(p.parts[-3], 9) < rank.get(best[k].parts[-3], 9):
            best[k] = p
    return sorted(best.values())


def label_for(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def read_boxes(path: Path, n_classes: int) -> np.ndarray:
    """(N, 5) array [class, xc, yc, w, h] (normalised) of a YOLO label file; empty if missing."""
    if not path.exists():
        return np.zeros((0, 5))
    return np.array(parse_label_text(path.read_text(encoding="utf-8"), n_classes), dtype=float).reshape(-1, 5)


def median_side(label_files, class_id: int, size_px: int, n_classes: int) -> float:
    """Median sqrt(w*h) in pixels of the boxes of one class (images of side size_px)."""
    sides = []
    for f in label_files:
        b = read_boxes(Path(f), n_classes)
        b = b[b[:, 0] == class_id]
        sides += list(np.sqrt(b[:, 3] * b[:, 4]) * size_px)
    if not sides:
        raise ValueError(f"no boxes of class {class_id} to estimate the scale")
    return float(np.median(sides))


def remap(boxes: np.ndarray, id_map: dict[int, int]) -> np.ndarray:
    """Keep boxes whose class is in id_map and translate the class IDs."""
    keep = np.isin(boxes[:, 0].astype(int), list(id_map))
    out = boxes[keep].copy()
    out[:, 0] = [id_map[int(c)] for c in out[:, 0]]
    return out


def place(img: np.ndarray, boxes: np.ndarray, scale: float, tile: int, tolerance: float,
          interp: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Rescale an image (and normalised boxes) to the project GSD and fit it into tile x tile pieces.

    Returns [(suffix, image, boxes)], boxes normalised to the piece; boxes cut by a piece edge are
    clipped and dropped when less than half of them remains.
    """
    h, w = img.shape[:2]
    nw, nh = round(w * scale), round(h * scale)
    if abs(nw - tile) <= tolerance * tile and abs(nh - tile) <= tolerance * tile:
        return [("", cv2.resize(img, (tile, tile), interpolation=interp), boxes.copy())]
    big = cv2.resize(img, (nw, nh), interpolation=interp)
    px = boxes.copy()
    px[:, [1, 3]] *= nw
    px[:, [2, 4]] *= nh
    x0, y0 = px[:, 1] - px[:, 3] / 2, px[:, 2] - px[:, 4] / 2
    x1, y1 = x0 + px[:, 3], y0 + px[:, 4]
    pieces = []
    for oy in tile_offsets(nh, tile, 0.2):
        for ox in tile_offsets(nw, tile, 0.2):
            canvas = np.zeros((tile, tile, 3), img.dtype)
            crop = big[oy:oy + tile, ox:ox + tile]
            canvas[:crop.shape[0], :crop.shape[1]] = crop
            cx0, cy0 = np.clip(x0 - ox, 0, tile), np.clip(y0 - oy, 0, tile)
            cx1, cy1 = np.clip(x1 - ox, 0, tile), np.clip(y1 - oy, 0, tile)
            area, full = (cx1 - cx0) * (cy1 - cy0), px[:, 3] * px[:, 4]
            ok = (cx1 > cx0) & (cy1 > cy0) & (area >= 0.5 * full)
            b = np.column_stack([px[ok, 0], (cx0[ok] + cx1[ok]) / 2 / tile, (cy0[ok] + cy1[ok]) / 2 / tile,
                                 (cx1[ok] - cx0[ok]) / tile, (cy1[ok] - cy0[ok]) / tile])
            pieces.append((f"_x{ox}_y{oy}", canvas, b))
    return pieces


def yolo_text(boxes: np.ndarray) -> str:
    return "".join(f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes)


def project_median_side(class_name: str, classes: list[str], tiles_dir: Path, tile: int) -> float:
    """Median box side of a class in the project's reviewed tiles (5 cm), excluding failed tiles."""
    excluded = load_excluded()
    files = [f for f in (tiles_dir / "labels").rglob("*.txt") if f.stem + ".png" not in excluded]
    return median_side(files, classes.index(class_name), tile, len(classes))


def convert(name: str, ds: dict, cfg: dict, out_root: Path = PUBLIC_DIR, tiles_dir: Path = TILES_DIR) -> pd.DataFrame:
    classes = load_classes()
    src = PROJECT_ROOT / ds["source"]
    pub_names = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))["names"]
    pub_names = list(pub_names.values()) if isinstance(pub_names, dict) else list(pub_names)
    id_map = {pub_names.index(p): classes.index(c) for p, c in ds["class_map"].items()}
    images = dedupe([p for p in src.glob("*/images/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    ref = ds["scale_reference"]["project"]
    ref_pub = pub_names.index(ds["scale_reference"]["public"])
    size0 = cv2.imread(str(images[0])).shape[1]
    pub_side = median_side([label_for(p) for p in images], ref_pub, size0, len(pub_names))
    our_side = project_median_side(ref, classes, tiles_dir, cfg["tile_size"])
    scale = our_side / pub_side
    print(f"{name}: {len(images)} distinct images; median {ref} side {pub_side:.1f} px vs {our_side:.1f} px "
          f"at 5 cm -> scale x{scale:.3f}, estimated original GSD {5 * scale * 640 / size0:.1f} cm (at {size0} px)")

    out = out_root / "tiles" / name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for p in images:
        img = cv2.imread(str(p))
        boxes = remap(read_boxes(label_for(p), len(pub_names)), id_map)
        for suffix, piece, b in place(img, boxes, scale, cfg["tile_size"], cfg["scale_tolerance"],
                                      INTERP[cfg["resampling"]]):
            stem = f"{name}_{source_key(p.name)}{suffix}"
            cv2.imwrite(str(out / "images" / f"{stem}.png"), piece, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            (out / "labels" / f"{stem}.txt").write_text(yolo_text(b), encoding="utf-8")
            rows.append({"tile": f"{stem}.png", "source_image": p.name, "split_in_source": p.parts[-3],
                         "scale": round(scale, 4), "instances": len(b),
                         **{f"n_{classes[c]}": int((b[:, 0] == c).sum()) for c in sorted(set(id_map.values()))}})
    manifest = pd.DataFrame(rows)
    if ds.get("pseudo_label"):
        added = pseudo_label(out, ds["pseudo_label"], classes)
        for c in ds["pseudo_label"]["classes"]:
            manifest[f"n_{c}_pseudo"] = manifest["tile"].map(lambda t: added.get(t, {}).get(c, 0))
    manifest.to_csv(out / "manifest.csv", index=False)
    lst = out_root / f"{name}_train.txt"
    lst.write_text("".join(f"./tiles/{name}/images/{t}\n" for t in manifest["tile"]), encoding="utf-8")
    return manifest


def free_boxes(new_xyxy: np.ndarray, existing_xyxy: np.ndarray, min_iou: float) -> np.ndarray:
    """Mask of new boxes that do not overlap any existing box with IoU >= min_iou."""
    if not len(existing_xyxy) or not len(new_xyxy):
        return np.ones(len(new_xyxy), bool)
    x0 = np.maximum(new_xyxy[:, None, 0], existing_xyxy[None, :, 0]); y0 = np.maximum(new_xyxy[:, None, 1], existing_xyxy[None, :, 1])
    x1 = np.minimum(new_xyxy[:, None, 2], existing_xyxy[None, :, 2]); y1 = np.minimum(new_xyxy[:, None, 3], existing_xyxy[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    iou = inter / (area(new_xyxy)[:, None] + area(existing_xyxy)[None, :] - inter + 1e-9)
    return ~(iou >= min_iou).any(1)


def pseudo_label(out: Path, cfg: dict, classes: list[str], batch: int = 8) -> dict[str, dict[str, int]]:
    """Add model detections of cfg['classes'] (conf >= cfg['conf']) to the converted labels where no
    labelled box is; returns {tile: {class: added}}. Pseudo-labels follow the project's guide for
    classes whose public labels use another criterion."""
    from ultralytics import YOLO

    model = YOLO(str(PROJECT_ROOT / cfg["model"]))
    ids = [classes.index(c) for c in cfg["classes"]]
    images = sorted((out / "images").glob("*.png"))
    added: dict[str, dict[str, int]] = {}
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        for img, r in zip(chunk, model.predict([str(p) for p in chunk], conf=cfg["conf"], classes=ids,
                                               verbose=False, quantize=16)):
            lab = out / "labels" / f"{img.stem}.txt"
            old = read_boxes(lab, len(classes))
            old_xyxy = np.column_stack([old[:, 1] - old[:, 3] / 2, old[:, 2] - old[:, 4] / 2,
                                        old[:, 1] + old[:, 3] / 2, old[:, 2] + old[:, 4] / 2])
            new_xyxy, new_cls = r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            keep = free_boxes(new_xyxy, old_xyxy, cfg["min_iou_free"])
            nb = new_xyxy[keep]
            new = np.column_stack([new_cls[keep], (nb[:, 0] + nb[:, 2]) / 2, (nb[:, 1] + nb[:, 3]) / 2,
                                   nb[:, 2] - nb[:, 0], nb[:, 3] - nb[:, 1]])
            if len(new):
                lab.write_text(yolo_text(np.vstack([old, new])), encoding="utf-8")
                added[img.name] = {classes[c]: int((new[:, 0] == c).sum()) for c in ids}
    return added


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="dataset key in configs/public_data.yaml")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    manifest = convert(args.name, cfg["datasets"][args.name], cfg)
    n_cols = [c for c in manifest.columns if c.startswith("n_")]
    print(f"{len(manifest)} tiles: " + ", ".join(f"{c[2:]} {manifest[c].sum()}" for c in n_cols))
    print(f"List for training: {PUBLIC_DIR / (args.name + '_train.txt')}")


if __name__ == "__main__":
    main()
