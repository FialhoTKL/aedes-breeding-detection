import cv2
import numpy as np
import pandas as pd
import pytest

from aedes.quality import background_mask, flag_tiles, load_excluded, tile_metrics

CFG = {
    "background_tolerance": 6, "block_size": 64, "structure_sigma": 3,
    "min_structure": 12, "smear_detail": 600, "min_sharpness": 700, "min_detail_p90": 2000,
    "max_smear_fraction": 0.3, "min_content_blocks": 10, "vegetation_exg": 20, "max_vegetation_share": 0.5,
}


def _textured(size=256, seed=0):
    """Sharp scene: coarse blobs (structure) plus fine texture (detail)."""
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(rng.integers(40, 215, (8, 8)).astype(np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    fine = rng.integers(-40, 40, (size, size))
    gray = np.clip(coarse.astype(int) + fine, 7, 248).astype(np.uint8)
    return cv2.merge([gray, gray, gray])


def test_sharp_tile_passes():
    m = tile_metrics(_textured(), CFG)
    assert m["sharpness"] > CFG["min_sharpness"]
    assert m["smear_fraction"] < CFG["max_smear_fraction"]


def test_blurred_tile_is_smeared_and_unsharp():
    blurred = cv2.GaussianBlur(_textured(), (0, 0), 4)
    m = tile_metrics(blurred, CFG)
    assert m["sharpness"] < CFG["min_sharpness"]
    assert m["smear_fraction"] > 0.9


def test_flat_area_is_not_counted_as_smear():
    flat = np.full((256, 256, 3), 120, np.uint8)  # roof, road or water: no content blocks
    m = tile_metrics(flat, CFG)
    assert m["content_blocks"] == 0 and m["smear_fraction"] == 0.0


def test_background_is_ignored():
    img = _textured()
    img[:, 128:] = 0  # black outside the footprint
    assert background_mask(img, 6)[:, 128:].all()
    m = tile_metrics(img, CFG)
    assert m["content_blocks"] <= 8  # only the 2x4 blocks on the image half can count
    assert tile_metrics(np.zeros((256, 256, 3), np.uint8), CFG)["content_blocks"] == 0


def test_flag_tiles():
    # "smooth": smooth scene with some sharp blocks; "few": 2 of 3 blocks is too little evidence
    q = pd.DataFrame({
        "sharpness": [2000, 300, 2000, 300, 300, 3000],
        "detail_p90": [9000, 900, 9000, 900, 5000, 8000],
        "smear_fraction": [0.1, 0.1, 0.5, 0.5, 0.0, 0.67],
        "content_blocks": [40, 40, 40, 40, 0, 3],
    }, index=["ok", "b", "s", "bs", "smooth", "few"])
    assert flag_tiles(q, CFG).tolist() == ["", "blur", "smear", "blur+smear", "", ""]


def test_apply_overrides():
    from aedes.quality import apply_overrides

    reason = pd.Series(["smear", "", ""], index=["a", "b", "c"])
    ov = pd.DataFrame({"tile": ["a", "b", "zz"], "action": ["keep", "exclude", "exclude"]})
    assert apply_overrides(reason, ov).tolist() == ["", "manual", ""]
    with pytest.raises(ValueError, match="unknown"):
        apply_overrides(reason, pd.DataFrame({"tile": ["a"], "action": ["drop"]}))


def test_load_excluded(tmp_path):
    f = tmp_path / "excluded_tiles.csv"
    f.write_text("tile,prefix,reason\nx-a_00000000_x0_y0.png,x-a,blur\n")
    assert load_excluded(f) == {"x-a_00000000_x0_y0.png"}
    assert load_excluded(tmp_path / "none.csv") == set()
    # local companion with the tiles of rasters left out of the dataset (not versioned)
    (tmp_path / "excluded_tiles_raster.csv").write_text("tile,prefix,reason\nz-b_00000000_x0_y0.png,z-b,raster\n")
    assert load_excluded(f) == {"x-a_00000000_x0_y0.png", "z-b_00000000_x0_y0.png"}


@pytest.mark.parametrize("size", [128, 200])
def test_partial_blocks_are_skipped(size):
    m = tile_metrics(_textured(size), {**CFG, "block_size": 128})
    assert m["content_blocks"] <= 1


def test_green_smooth_blocks_do_not_count_as_smear():
    blurred = cv2.GaussianBlur(_textured(), (0, 0), 4)
    green = blurred.copy()
    green[..., 1] = np.clip(green[..., 1].astype(int) + 60, 0, 255)  # crop field: smooth and green
    assert tile_metrics(blurred, CFG)["smear_fraction"] > 0.9
    m = tile_metrics(green, CFG)
    assert m["content_blocks"] == 0 and m["smear_fraction"] == 0.0
    assert m["sharpness"] < CFG["min_sharpness"]  # still caught by the blur rule if the tile is soft


def test_vectorised_block_metrics_match_masked_loop():
    from aedes.quality import block_metrics

    rng = np.random.default_rng(3)
    gray = rng.integers(0, 255, (300, 260)).astype(np.uint8)
    valid = np.ones_like(gray, bool)
    valid[:40, :] = False  # first block row is only partly valid
    detail, structure, _ = block_metrics(gray, valid, 64, 3)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3)
    exp_d, exp_s = [], []
    for y in range(0, 256, 64):
        for x in range(0, 256, 64):
            v = valid[y:y + 64, x:x + 64]
            if v.mean() >= 0.9:
                exp_d.append(lap[y:y + 64, x:x + 64][v].var())
                exp_s.append(smooth[y:y + 64, x:x + 64][v].std())
    np.testing.assert_allclose(detail, exp_d, rtol=1e-4)
    np.testing.assert_allclose(structure, exp_s, rtol=1e-4)


def test_apply_raster_exclusion():
    from aedes.quality import apply_raster_exclusion

    reason = pd.Series(["", "blur", ""], index=["a", "b", "c"])
    source = pd.Series(["orto_descartada.tif", "orto_descartada.tif", "rio_claro.tif"])
    assert apply_raster_exclusion(reason, source, {"orto_descartada"}).tolist() == ["raster", "raster", ""]
    assert apply_raster_exclusion(reason, source, set()).tolist() == ["", "blur", ""]
