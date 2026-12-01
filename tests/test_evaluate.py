import numpy as np
import pandas as pd
import pytest

from aedes.evaluate import gsd_band, guard_test, heldout_tiles, match, metrics_table, read_labels

NAMES = ["pool", "tire"]


def test_match_greedy_by_confidence_and_iou_thresholds():
    gt_cls, gt_box = np.array([1]), np.array([[0, 0, 10, 10]])
    pred_box = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 7.2]])   # exact, duplicate, IoU 0.72
    tp = match(gt_cls, gt_box, np.array([1, 1, 1]), pred_box, np.array([0.5, 0.9, 0.8]))
    assert tp[1].all() and not tp[0].any()                     # the most confident exact box takes the object
    assert not tp[2].any()                                     # object already taken at every threshold
    tp = match(gt_cls, gt_box, np.array([1]), pred_box[2:], np.array([0.8]))
    assert tp[0, :5].all() and not tp[0, 5:].any()             # IoU 0.72: hit at 0.50-0.70, miss above
    assert not match(gt_cls, gt_box, np.array([0]), pred_box[:1], np.array([0.9])).any()   # wrong class


def _rec(tile, gt_cls, tp, conf, pred_cls):
    return {"tile": tile, "target_cls": np.array(gt_cls), "tp": np.array(tp, bool).reshape(-1, 10),
            "conf": np.array(conf, float), "pred_cls": np.array(pred_cls)}


def test_metrics_table_perfect_and_missed():
    recs = [_rec("a", [0], [[True] * 10], [0.9], [0]), _rec("b", [1], np.zeros((0, 10)), [], [])]
    t = metrics_table(recs, NAMES)
    assert t.loc["pool", "map50"] == pytest.approx(1.0, abs=0.01) and t.loc["pool", "recall"] == pytest.approx(1.0)
    assert t.loc["tire", "map50"] == 0 and t.loc["tire", "instances"] == 1
    assert t.loc["all", "map50"] == pytest.approx(0.5, abs=0.01) and t.loc["all", "instances"] == 2


def test_read_labels_to_pixels(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("1 0.5 0.5 0.1 0.2\n")
    cls, box = read_labels(f, 1000)
    assert cls.tolist() == [1] and np.allclose(box, [[450, 400, 550, 600]])
    assert read_labels(tmp_path / "missing.txt", 1000)[0].size == 0


def test_heldout_tiles_skip_blocks_with_training_tiles():
    rows = [{"tile": f"r_{x}_{y}.png", "source_raster": "r.tif", "x_off": x, "y_off": y, "width": 1024, "height": 1024}
            for x in (0, 2048, 4096, 6144) for y in (0,)]
    index = pd.DataFrame(rows)
    train = {"r_0_0.png"}                                     # block r:0_0 holds tiles at x 0 and 2048
    out = heldout_tiles(index, set(index["tile"]), train, 4096)
    assert out == ["r_4096_0.png", "r_6144_0.png"]


def test_gsd_band():
    edges = [2, 4, 7, 10]
    assert gsd_band(1.96, edges) == "2-4 cm" and gsd_band(3.1, edges) == "2-4 cm"
    assert gsd_band(4.87, edges) == "4-7 cm" and gsd_band(8, edges) == "7-10 cm" and gsd_band(18.7, edges) == ">10 cm"


def test_guard_test_runs_once_per_weights(tmp_path):
    w = tmp_path / "best.pt"
    w.write_bytes(b"weights v1")
    log = tmp_path / "eval" / "test_log.csv"
    guard_test(w, log, force=False)
    with pytest.raises(SystemExit, match="once"):
        guard_test(w, log, force=False)
    guard_test(w, log, force=True)                            # explicit repeat is allowed and logged
    w.write_bytes(b"weights v2")                              # new model version: allowed
    guard_test(w, log, force=False)
    assert len(pd.read_csv(log)) == 3
