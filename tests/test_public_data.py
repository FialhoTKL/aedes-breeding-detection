from pathlib import Path

import cv2
import numpy as np
import pytest

from aedes.public_data import dedupe, free_boxes, median_side, place, remap, source_key


def test_source_key_strips_roboflow_suffix():
    assert source_key("Q1015_31_ATV-017-3_PNG_jpg.rf.8fc48e187df63ea4.jpg") == "Q1015_31_ATV-017-3_PNG"
    assert source_key("plain_image.jpg") == "plain_image"


def test_dedupe_keeps_one_copy_preferring_train(tmp_path):
    files = [tmp_path / "valid" / "images" / "A_PNG_jpg.rf.111.jpg",
             tmp_path / "train" / "images" / "A_PNG_jpg.rf.222.jpg",
             tmp_path / "test" / "images" / "B_PNG_jpg.rf.333.jpg"]
    out = dedupe(files)
    assert sorted(p.parts[-3] for p in out) == ["test", "train"] and len(out) == 2


def test_remap_drops_unmapped_classes():
    boxes = np.array([[0, 0.5, 0.5, 0.1, 0.1], [1, 0.2, 0.2, 0.3, 0.3]])
    out = remap(boxes, {1: 0})                          # public "Piscina"(1) -> pool(0); "Caixa"(0) dropped
    assert out.tolist() == [[0, 0.2, 0.2, 0.3, 0.3]]


def test_median_side(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.025 0.025\n0 0.5 0.5 0.05 0.05\n1 0.5 0.5 0.5 0.5\n")
    assert median_side([f], 0, 640, 2) == pytest.approx(0.0375 * 640)


def test_place_resizes_to_tile_when_close():
    img = np.zeros((640, 640, 3), np.uint8)
    boxes = np.array([[2, 0.5, 0.5, 0.1, 0.1]])
    pieces = place(img, boxes, 1.587, 1024, 0.05, cv2.INTER_LINEAR)   # 640 x 1.587 = 1016 -> 1024
    assert len(pieces) == 1 and pieces[0][1].shape == (1024, 1024, 3)
    assert np.allclose(pieces[0][2], boxes)                            # normalised boxes unchanged


def test_place_tiles_and_pads_otherwise():
    img = np.zeros((1000, 1000, 3), np.uint8)
    boxes = np.array([[0, 0.1, 0.1, 0.02, 0.02], [0, 0.9, 0.9, 0.02, 0.02]])
    pieces = place(img, boxes, 2.0, 1024, 0.05, cv2.INTER_LINEAR)     # 2000 px, 20% overlap -> 3 x 3 tiles
    assert len(pieces) == 9 and all(p.shape == (1024, 1024, 3) for _, p, _ in pieces)
    first = dict((k, b) for k, _, b in pieces)["_x0_y0"]
    assert len(first) == 1 and np.allclose(first[0, 1:3], [200 / 1024, 200 / 1024])   # box at (200, 200) px
    small = place(np.zeros((300, 300, 3), np.uint8), boxes, 1.0, 1024, 0.05, cv2.INTER_LINEAR)
    assert len(small) == 1 and small[0][1].shape == (1024, 1024, 3)   # padded, not upscaled
    assert np.allclose(small[0][2][:, 1:3], boxes[:, 1:3] * 300 / 1024)


def test_free_boxes_skips_boxes_over_human_labels():
    new = np.array([[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.6, 0.6]])
    human = np.array([[0.11, 0.11, 0.21, 0.21]])
    assert free_boxes(new, human, 0.3).tolist() == [False, True]
    assert free_boxes(new, np.zeros((0, 4)), 0.3).all()
