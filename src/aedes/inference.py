"""Inference on a georeferenced orthomosaic: windows -> batched YOLO -> global merge -> GeoJSON/CSV.

1. The input GeoTIFF is opened at the project GSD (5 cm). A raster already at 5 cm in a projected CRS
   is read as is; otherwise it is warped on the fly (rasterio WarpedVRT, same resampling as
   `aedes.resample`), to SIRGAS 2000 / UTM when it is in degrees. Nothing is written to disk.
2. The 5 cm grid is cut into 1024 px windows with 20% overlap (same as training), read one window at a
   time by a background thread; windows with almost no image (nodata, alpha, white/black border) are
   skipped.
3. Windows go to the GPU in batches (FP16). Optional SAHI mode adds sliced predictions per window
   (small objects such as tyres are seen larger).
4. Detections from all windows are merged globally: same-class duplicates by IoU, objects cut by a
   window edge by IoS between windows (the partial and the full box are fused into their union, as in
   SAHI's greedy NMM), and class flips of the same object (e.g. tyre vs water tank in neighbouring
   windows) by a high cross-class IoU.
5. Boxes are georeferenced and exported (see aedes.export).

The model output is a *potential* breeding site; nothing here claims larvae are present.
"""

import argparse
import itertools
import json
import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from pyproj import CRS as PyprojCRS
from affine import Affine
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform_bounds
from rasterio.windows import Window
from shapely import STRtree, box as shapely_box

from aedes.classes import PROJECT_ROOT, active_class_ids, load_classes
from aedes.resample import target_crs
from aedes.tiling import tile_offsets, valid_mask

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "inference.yaml"
PREPROCESS_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"
DET_COLUMNS = ["x_min", "y_min", "x_max", "y_max", "confidence", "class_id", "window"]
GSD_TOLERANCE = 0.01  # relative; within 1% of the target GSD the raster is read without warping


# --- Raster at the project GSD --------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """Pixel grid inference runs on (the 5 cm working raster)."""
    width: int
    height: int
    transform: object
    crs: object
    warped: bool


def needs_warp(crs, transform, gsd: float) -> bool:
    """True unless the raster is projected, north-up and already at gsd (within 1%)."""
    if crs is None or not crs.is_projected:
        return True
    north_up = transform.b == 0 and transform.d == 0
    return not (north_up and abs(abs(transform.a) - gsd) <= GSD_TOLERANCE * gsd
                and abs(abs(transform.e) - gsd) <= GSD_TOLERANCE * gsd)


class ScaledReader:
    """Read-only view of a projected, north-up raster resampled to another pixel size.

    Each window is read from the matching (fractional) source window with GDAL's resampling, which is
    much faster than the general warper for a pure change of scale.
    """

    def __init__(self, src, gsd: float, resampling: str):
        self.src, self.resampling = src, Resampling[resampling]
        self.kx, self.ky = gsd / abs(src.transform.a), gsd / abs(src.transform.e)  # source px per target px
        self.width, self.height = int(src.width / self.kx), int(src.height / self.ky)
        t = src.transform
        self.transform = Affine(gsd * np.sign(t.a), 0, t.c, 0, gsd * np.sign(t.e), t.f)
        self.count, self.dtypes = src.count, src.dtypes

    def read(self, window: Window) -> np.ndarray:
        c, r, w, h = window.col_off, window.row_off, window.width, window.height
        src_win = Window(c * self.kx, r * self.ky,
                         min(w * self.kx, self.src.width - c * self.kx), min(h * self.ky, self.src.height - r * self.ky))
        return self.src.read(window=src_win, out_shape=(self.count, h, w), resampling=self.resampling)


@contextmanager
def open_at_gsd(path: str | Path, gsd: float, resampling: str = "lanczos"):
    """Yield (dataset, Grid) with the raster at `gsd` m/px, resampling in memory only when needed."""
    with rasterio.open(path) as src:
        if not needs_warp(src.crs, src.transform, gsd):
            yield src, Grid(src.width, src.height, src.transform, src.crs, warped=False)
            return
        if src.crs is None:
            raise ValueError(f"{path}: raster without CRS; a georeferenced orthomosaic is required")
        if src.crs.is_projected and src.transform.b == 0 and src.transform.d == 0:
            scaled = ScaledReader(src, gsd, resampling)  # same CRS, only the pixel size changes
            yield scaled, Grid(scaled.width, scaled.height, scaled.transform, src.crs, warped=True)
            return
        lon0, lat0, lon1, lat1 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        center = ((lon0 + lon1) / 2, (lat0 + lat1) / 2)
        dst_crs = rasterio.crs.CRS.from_wkt(target_crs(PyprojCRS.from_wkt(src.crs.to_wkt()), center).to_wkt())
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=gsd)
        add_alpha = src.count < 4 and src.nodata is None  # mark the area outside the source footprint
        with WarpedVRT(src, crs=dst_crs, transform=transform, width=width, height=height,
                       resampling=Resampling[resampling], add_alpha=add_alpha,
                       warp_mem_limit=512, warp_extras={"NUM_THREADS": "ALL_CPUS"}) as vrt:
            yield vrt, Grid(width, height, transform, dst_crs, warped=True)


def window_offsets(width: int, height: int, size: int, overlap: float) -> list[tuple[int, int]]:
    """Upper-left corners of the inference windows (same layout as the training tiles)."""
    return [(x, y) for y in tile_offsets(height, size, overlap) for x in tile_offsets(width, size, overlap)]


def read_window(ds, x: int, y: int, size: int) -> np.ndarray:
    """(bands, size, size) window, zero-padded past the raster edge (WarpedVRT has no boundless reads)."""
    w, h = min(size, ds.width - x), min(size, ds.height - y)
    out = np.zeros((ds.count, size, size), dtype=ds.dtypes[0])
    out[:, :h, :w] = ds.read(window=Window(x, y, w, h))
    return out


def iter_windows(ds, offsets, size: int, tolerance: int, min_valid: float):
    """Yield (index, x_off, y_off, BGR uint8 image) for windows with enough valid pixels."""
    for i, (x, y) in enumerate(offsets):
        data = read_window(ds, x, y, size)
        if data.shape[0] < 3:
            data = np.repeat(data[:1], 3, axis=0)  # single-band raster: grey to 3 channels
        if valid_mask(data, tolerance).mean() < min_valid:
            continue
        bgr = np.ascontiguousarray(data[2::-1].transpose(1, 2, 0))  # (3,H,W) RGB -> (H,W,3) BGR
        yield i, x, y, bgr


def batched(items, n: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def prefetch(iterable, depth: int = 2):
    """Run a generator in a background thread (raster reads overlap with GPU work)."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()
    error: list[BaseException] = []

    def worker():
        try:
            for item in iterable:
                q.put(item)
        except BaseException as e:  # re-raised in the consumer
            error.append(e)
        finally:
            q.put(done)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not done:
        yield item
    if error:
        raise error[0]


# --- Global merge ---------------------------------------------------------------------------------


def box_areas(b: np.ndarray) -> np.ndarray:
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def merge_detections(det: pd.DataFrame, iou: float, ios: float, cross_class_iou: float) -> pd.DataFrame:
    """Greedy merge of detections from overlapping windows, highest confidence first.

    A remaining box is a duplicate of the kept box when:
    - same class and IoU >= iou (ordinary NMS);
    - same class, from another window and IoS (intersection over the smaller box) >= ios: an object
      cut by a window edge; the kept box grows to the union of both;
    - different class and IoU >= cross_class_iou: the same object labelled differently by two
      windows (nested objects of different classes have low IoU and are kept).
    """
    if det.empty:
        return det.copy()
    b = det[["x_min", "y_min", "x_max", "y_max"]].to_numpy(float)
    conf = det["confidence"].to_numpy(float)
    cls = det["class_id"].to_numpy()
    win = det["window"].to_numpy()
    area = box_areas(b)
    tree = STRtree([shapely_box(*r) for r in b])
    left, right = tree.query([shapely_box(*r) for r in b], predicate="intersects")
    neighbours = [[] for _ in range(len(b))]
    for i, j in zip(left, right):
        if i != j:
            neighbours[i].append(j)

    out = b.copy()
    alive = np.ones(len(b), bool)
    keep = []
    for i in np.argsort(-conf, kind="stable"):
        if not alive[i]:
            continue
        alive[i] = False
        keep.append(i)
        cand = np.array([j for j in neighbours[i] if alive[j]], dtype=int)
        if not len(cand):
            continue
        ix0 = np.maximum(b[i, 0], b[cand, 0]); iy0 = np.maximum(b[i, 1], b[cand, 1])
        ix1 = np.minimum(b[i, 2], b[cand, 2]); iy1 = np.minimum(b[i, 3], b[cand, 3])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        iou_v = inter / np.maximum(area[i] + area[cand] - inter, 1e-9)
        ios_v = inter / np.maximum(np.minimum(area[i], area[cand]), 1e-9)
        same = cls[cand] == cls[i]
        cut = same & (win[cand] != win[i]) & (ios_v >= ios)
        dup = (same & (iou_v >= iou)) | cut | (~same & (iou_v >= cross_class_iou))
        if cut.any():
            m = cand[cut]
            out[i] = [min(out[i, 0], b[m, 0].min()), min(out[i, 1], b[m, 1].min()),
                      max(out[i, 2], b[m, 2].max()), max(out[i, 3], b[m, 3].max())]
        alive[cand[dup]] = False

    keep = np.array(keep, dtype=int)
    merged = det.iloc[keep].copy()
    merged[["x_min", "y_min", "x_max", "y_max"]] = out[keep]
    return merged.sort_values("confidence", ascending=False).reset_index(drop=True)


# --- Model ----------------------------------------------------------------------------------------


class Predictor:
    """Wraps the Ultralytics model (and SAHI when enabled); returns per-image detections."""

    def __init__(self, cfg: dict):
        from ultralytics import YOLO  # heavy import, only when predicting

        self.cfg = cfg
        self.classes = cfg.get("classes") or active_class_ids()  # configs/classes.yaml
        self.model = YOLO(cfg["model"])
        self.names = self.model.names
        self.sahi_model = None
        if cfg.get("sahi"):
            from sahi import AutoDetectionModel

            self.sahi_model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics", model_path=str(cfg["model"]), confidence_threshold=cfg["conf"],
                device=self._device(), image_size=cfg["tile_size"])
        # one-time CUDA/cuDNN warm-up outside the timed run (it takes seconds on the first batch)
        blank = np.zeros((cfg["tile_size"], cfg["tile_size"], 3), np.uint8)
        self.predict([blank] * (1 if self.sahi_model is not None else cfg["batch_size"]))

    def _device(self) -> str:
        d = str(self.cfg["device"])
        return f"cuda:{d}" if d.isdigit() else d

    def predict(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """(K, 6) arrays [x0, y0, x1, y1, conf, class] in window pixels, one per image."""
        if self.sahi_model is not None:
            return [self._predict_sahi(img) for img in images]
        results = self.model.predict(images, imgsz=self.cfg["tile_size"], conf=self.cfg["conf"],
                                     iou=self.cfg["iou"], quantize=16 if self.cfg["half"] else None,
                                     device=self.cfg["device"], batch=len(images), classes=self.classes,
                                     verbose=False)
        out = []
        for r in results:
            bx = r.boxes
            out.append(np.column_stack([bx.xyxy.cpu().numpy(), bx.conf.cpu().numpy(), bx.cls.cpu().numpy()])
                       if len(bx) else np.zeros((0, 6)))
        return out

    def _predict_sahi(self, bgr: np.ndarray) -> np.ndarray:
        from sahi.predict import get_sliced_prediction

        s = self.cfg["sahi_slice"]
        res = get_sliced_prediction(bgr[:, :, ::-1].copy(), self.sahi_model, slice_height=s, slice_width=s,
                                    overlap_height_ratio=self.cfg["sahi_overlap"],
                                    overlap_width_ratio=self.cfg["sahi_overlap"],
                                    perform_standard_pred=True, postprocess_type="GREEDYNMM",
                                    postprocess_match_metric="IOS",
                                    postprocess_match_threshold=self.cfg["ios"], verbose=0)
        rows = [[*p.bbox.to_xyxy(), p.score.value, p.category.id] for p in res.object_prediction_list
                if p.category.id in self.classes]
        return np.array(rows, dtype=float).reshape(-1, 6)


# --- Pipeline -------------------------------------------------------------------------------------


def detect(path: str | Path, cfg: dict, predictor: Predictor,
           max_windows: int | None = None) -> tuple[pd.DataFrame, Grid, dict]:
    """Run the model over the whole raster; boxes in the 5 cm working grid, merged across windows.

    max_windows limits the number of windows predicted (speed benchmarks on a part of the raster).
    """
    size = cfg["tile_size"]
    stats = {"windows_total": 0, "windows_predicted": 0}
    rows = []
    t0 = time.perf_counter()
    with open_at_gsd(path, cfg["gsd_m"], cfg["resampling"]) as (ds, grid):
        offsets = window_offsets(grid.width, grid.height, size, cfg["overlap"])
        stats["windows_total"] = len(offsets)
        windows = iter_windows(ds, offsets, size, cfg["background_tolerance"], cfg["min_valid_fraction"])
        if max_windows is not None:
            windows = itertools.islice(windows, max_windows)
        for batch in prefetch(batched(windows, cfg["batch_size"])):
            preds = predictor.predict([img for *_, img in batch])
            stats["windows_predicted"] += len(batch)
            for (i, x, y, _), p in zip(batch, preds):
                if len(p):
                    p = p.copy()
                    p[:, [0, 2]] += x
                    p[:, [1, 3]] += y
                    rows.append(np.column_stack([p, np.full(len(p), i)]))
    raw = pd.DataFrame(np.vstack(rows) if rows else np.zeros((0, 7)), columns=DET_COLUMNS)
    raw[["x_min", "x_max"]] = raw[["x_min", "x_max"]].clip(0, grid.width)
    raw[["y_min", "y_max"]] = raw[["y_min", "y_max"]].clip(0, grid.height)
    raw = raw.astype({"class_id": int, "window": int})
    det = merge_detections(raw, cfg["iou"], cfg["ios"], cfg["cross_class_iou"])
    seconds = time.perf_counter() - t0
    area_km2 = grid.width * grid.height * cfg["gsd_m"] ** 2 / 1e6
    stats |= {"raw_detections": len(raw), "detections": len(det), "seconds": round(seconds, 2),
              "windows_per_s": round(stats["windows_predicted"] / seconds, 2) if seconds else None,
              "area_km2_grid": round(area_km2, 4),
              "seconds_per_km2": round(seconds / area_km2, 1) if area_km2 else None}
    return det, grid, stats


def load_config(path: str | Path = DEFAULT_CONFIG, preprocess: str | Path = PREPROCESS_CONFIG) -> dict:
    """Inference config plus GSD, resampling and background tolerance from preprocess.yaml."""
    pre = yaml.safe_load(Path(preprocess).read_text(encoding="utf-8"))
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = {"gsd_m": pre["gsd_m"], "resampling": pre["resampling"],
           "background_tolerance": pre["background_tolerance"]} | cfg
    model = Path(cfg["model"])
    cfg["model"] = str(model if model.is_absolute() or not (PROJECT_ROOT / model).exists() else PROJECT_ROOT / model)
    return cfg


def main(argv: list[str] | None = None) -> None:
    from aedes.export import export_all

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="orthomosaic GeoTIFF")
    parser.add_argument("--model", help="overrides model in the config")
    parser.add_argument("--conf", type=float, help="overrides conf")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs"), help="results go to <out>/<raster stem>/")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", help="overrides device (e.g. 0 or cpu)")
    parser.add_argument("--batch", type=int, help="overrides batch_size")
    parser.add_argument("--sahi", action="store_true", help="enable SAHI sliced prediction")
    parser.add_argument("--no-preview", action="store_true", help="skip the annotated image")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    for key, value in [("model", args.model), ("conf", args.conf), ("device", args.device),
                       ("batch_size", args.batch)]:
        if value is not None:
            cfg[key] = value
    if args.sahi:
        cfg["sahi"] = True
    if str(cfg["device"]) == "cpu":
        cfg["half"] = False

    src = Path(args.input)
    predictor = Predictor(cfg)
    det, grid, stats = detect(src, cfg, predictor)
    out_dir = Path(args.out) / src.stem
    paths = export_all(det, grid, src, out_dir, load_classes(), cfg, stats, preview=not args.no_preview)
    print(json.dumps(stats, indent=2))
    counts = det["class_id"].map(dict(enumerate(load_classes()))).value_counts().rename_axis(None)
    print("\nPotential breeding sites by class:\n" + (counts.to_string() if len(counts) else "(none)"))
    print("\n" + "\n".join(f"{k}: {v}" for k, v in paths.items()))


if __name__ == "__main__":
    main()
