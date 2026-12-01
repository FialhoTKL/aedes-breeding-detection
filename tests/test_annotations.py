import numpy as np
import pandas as pd
import pytest

from aedes.annotations import (
    LabelError,
    builtup_score,
    collect_batch,
    label_path_for,
    label_table,
    parse_label_text,
    sample_tiles,
    site_quotas,
    summarize,
    unsaved_prelabels,
    write_prelabels,
    yolo_lines,
)

CLASSES = ["pool", "tire", "water_tank", "tarp"]


def test_parse_label_text_valid_and_empty():
    assert parse_label_text("0 0.5 0.5 0.2 0.1\n3 0.1 0.9 0.2 0.2\n", 4) == [
        (0, 0.5, 0.5, 0.2, 0.1),
        (3, 0.1, 0.9, 0.2, 0.2),
    ]
    assert parse_label_text("", 4) == []  # reviewed negative


@pytest.mark.parametrize(
    "text, msg",
    [
        ("4 0.5 0.5 0.1 0.1", "class id"),
        ("-1 0.5 0.5 0.1 0.1", "class id"),
        ("0 0.5 0.5 0.1", "expected 5"),
        ("0 1.2 0.5 0.1 0.1", "outside"),
        ("0 0.98 0.5 0.1 0.1", "outside"),
        ("0 0.5 0.5 0 0.1", "non-positive"),
        ("a 0.5 0.5 0.1 0.1", "line 1"),
    ],
)
def test_parse_label_text_rejects(text, msg):
    with pytest.raises(LabelError, match=msg):
        parse_label_text(text, 4)


def test_label_path_mirrors_image_layout(tmp_path):
    p = label_path_for("barreiras-a01_00000000_x0_y819.png", tmp_path)
    assert p == tmp_path / "barreiras-a01" / "barreiras-a01_00000000_x0_y819.txt"


def test_builtup_score():
    img = np.zeros((10, 10, 3), np.uint8)
    img[:] = (60, 160, 60)  # BGR green -> vegetation
    img[:5] = (150, 150, 150)  # grey roof
    img[:, 0] = 255  # white background column
    assert builtup_score(img, exg_threshold=20, tolerance=6) == pytest.approx(45 / 90)


def test_site_quotas_sum_floor_and_cap():
    counts = pd.Series({"a": 1000, "b": 100, "c": 5})
    q = site_quotas(counts, 100, min_per_site=10)
    assert q.sum() == 100
    assert q["c"] == 5  # capped by availability
    assert q["b"] >= 10 and q["a"] > q["b"]


def _index(n_per_site):
    rows = []
    for site, n in n_per_site.items():
        rows += [{"tile": f"x-{site}_00000000_x{i}_y0.png", "city": "x", "site": site} for i in range(n)]
    return pd.DataFrame(rows)


def test_sample_tiles_is_deterministic_and_unique():
    index = _index({"a": 200, "b": 30})
    scores = pd.Series(np.linspace(0, 1, len(index)), index=index["tile"])
    cfg = {"min_per_site": 10, "base_weight": 0.2}
    s1 = sample_tiles(index, scores, 50, cfg, seed=1)
    s2 = sample_tiles(index, scores, 50, cfg, seed=1)
    assert len(s1) == 50 and s1["tile"].is_unique
    assert s1["tile"].tolist() == s2["tile"].tolist()
    assert (s1["site"] == "b").sum() >= 10


def _batch(tmp_path, labels: dict[str, str]):
    root = tmp_path / "batches" / "b1"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "labels" / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    for tile, text in labels.items():
        (root / "images" / f"{tile}.png").write_bytes(b"")
        if text is not None:
            (root / "labels" / f"{tile}.txt").write_text(text)
    return root


def test_collect_batch_copies_valid_and_counts_pending(tmp_path):
    root = _batch(tmp_path, {
        "x-a_00000000_x0_y0": "1 0.5 0.5 0.02 0.02\n",
        "x-a_00000000_x819_y0": "",  # negative
        "x-a_00000000_x1638_y0": None,  # not reviewed
    })
    res = collect_batch(root, tmp_path / "labels", CLASSES)
    assert res == {"tiles": 3, "reviewed": 2, "pending": 1, "unsaved_prelabels": 0}
    assert (tmp_path / "labels" / "x-a" / "x-a_00000000_x819_y0.txt").read_text() == ""


def test_collect_batch_rejects_invalid_and_copies_nothing(tmp_path):
    root = _batch(tmp_path, {"x-a_00000000_x0_y0": "1 0.5 0.5 0.02 0.02", "x-a_00000000_x1_y0": "9 0.5 0.5 0.1 0.1"})
    with pytest.raises(LabelError, match="x1_y0"):
        collect_batch(root, tmp_path / "labels", CLASSES)
    assert not (tmp_path / "labels").exists()


def test_collect_batch_rejects_reordered_classes(tmp_path):
    root = _batch(tmp_path, {"x-a_00000000_x0_y0": ""})
    (root / "labels" / "classes.txt").write_text("tire\npool\nwater_tank\ntarp\n")
    with pytest.raises(LabelError, match="class order"):
        collect_batch(root, tmp_path / "labels", CLASSES)


def test_label_table_and_summary(tmp_path):
    labels = tmp_path / "labels" / "x-a"
    labels.mkdir(parents=True)
    (labels / "x-a_00000000_x0_y0.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.0125 0.0125\n")
    (labels / "x-a_00000000_x819_y0.txt").write_text("")
    index = pd.DataFrame({
        "tile": ["x-a_00000000_x0_y0.png", "x-a_00000000_x819_y0.png"],
        "city": "x", "site": "a", "width": 1024,
    })
    s = summarize(label_table(tmp_path / "labels", index, CLASSES))
    assert s["reviewed_tiles"] == 2
    assert s["negative_fraction"] == 0.5
    assert s["instances_by_class_city"].loc["total", "total"] == 2
    assert s["median_box_px"]["tire"] == pytest.approx(12.8)


def test_from_rasters():
    from aedes.annotations import from_rasters

    index = pd.DataFrame({"tile": ["a", "b"], "source_raster": ["indiana_ortofoto_4cm_rgb_001.tif", "rio_claro.tif"]})
    assert from_rasters(index, {"indiana_ortofoto_4cm_rgb_001"}).tolist() == [True, False]
    assert from_rasters(index, set()).tolist() == [False, False]


def test_yolo_lines_clips_and_skips_degenerate():
    text = yolo_lines([1, 2, 0], [[0.4, 0.4, 0.6, 0.5], [-0.1, 0.9, 0.1, 1.2], [0.3, 0.3, 0.3, 0.4]])
    boxes = parse_label_text(text, 4)
    assert len(boxes) == 2 and boxes[0] == pytest.approx((1, 0.5, 0.45, 0.2, 0.1))
    assert boxes[1] == pytest.approx((2, 0.05, 0.95, 0.1, 0.1))   # clipped to the image
    assert yolo_lines([], np.zeros((0, 4))) == ""


def test_prelabels_are_collected_only_after_saving(tmp_path):
    root = _batch(tmp_path, {"x-a_00000000_x0_y0": None, "x-a_00000000_x819_y0": None,
                             "x-a_00000000_x1638_y0": "0 0.5 0.5 0.1 0.1\n"})  # labelled by hand
    preds = [("x-a_00000000_x0_y0.png", [1], [[0.4, 0.4, 0.6, 0.6]]),
             ("x-a_00000000_x819_y0.png", [], np.zeros((0, 4))),
             ("x-a_00000000_x1638_y0.png", [3], [[0.1, 0.1, 0.2, 0.2]])]
    manifest = write_prelabels(root, preds, len(CLASSES))
    assert manifest["status"].tolist() == ["prelabelled", "empty", "existing"]
    assert not (root / "labels" / "x-a_00000000_x819_y0.txt").exists()
    assert (root / "labels" / "x-a_00000000_x1638_y0.txt").read_text() == "0 0.5 0.5 0.1 0.1\n"
    with pytest.raises(FileExistsError):
        write_prelabels(root, preds, len(CLASSES))

    assert unsaved_prelabels(root) == {"x-a_00000000_x0_y0.png"}
    res = collect_batch(root, tmp_path / "labels", CLASSES)
    assert res == {"tiles": 3, "reviewed": 1, "pending": 2, "unsaved_prelabels": 1}

    # saved in LabelImg (same content, new timestamp) -> reviewed
    path = root / "labels" / "x-a_00000000_x0_y0.txt"
    path.write_text(path.read_text())
    st = path.stat()
    import os
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert unsaved_prelabels(root) == set()
    res = collect_batch(root, tmp_path / "labels", CLASSES)
    assert res["reviewed"] == 2 and res["unsaved_prelabels"] == 0
