import numpy as np
import pandas as pd

from aedes.splits import assign_blocks, cap_negatives, make_splits, overlaps_val, split_cost

CFG = {"block_size_px": 2048, "val_fraction": 0.25, "min_blocks_for_val": 2,
       "max_train_negative_fraction": 0.2, "seed": 0, "max_overshoot": 3.0}


def _grid(raster="r.tif", n=8, step=819, size=1024, city="c"):
    """n x n tiles with 20% overlap; one pool in every tile on the diagonal, the rest negatives."""
    rows = []
    for i in range(n):
        for j in range(n):
            rows.append({"tile": f"{raster}_{i}_{j}", "image_path": f"images/{city}/{raster}_{i}_{j}.png",
                         "city": city, "site": "s", "source_raster": raster,
                         "x_off": j * step, "y_off": i * step, "width": size, "height": size,
                         "n_0": int(i == j)})
    t = pd.DataFrame(rows).set_index("tile")
    t["instances"] = t["n_0"]
    return t


def test_assign_blocks_uses_tile_centre():
    t = _grid(n=3)
    blocks = assign_blocks(t, 2048)
    assert blocks["r.tif_0_0"] == "r:0_0"     # centre (512, 512)
    assert blocks["r.tif_2_2"] == "r:1_1"     # centre (2150, 2150)


def test_overlaps_val_finds_neighbours_only():
    t = _grid(n=3)
    is_val = pd.Series(False, index=t.index)
    is_val["r.tif_0_0"] = True
    hit = overlaps_val(t, is_val)
    assert hit[["r.tif_0_1", "r.tif_1_0", "r.tif_1_1"]].all()
    assert not hit[["r.tif_0_0", "r.tif_0_2", "r.tif_2_2"]].any()


def test_cap_negatives():
    neg = pd.Series([False] * 8 + [True] * 10)
    keep = cap_negatives(neg, 0.2, seed=0)
    assert keep[~neg].all() and keep[neg].sum() == 2     # 2 / (8 + 2) = 20%
    assert cap_negatives(pd.Series([False, True]), 0.5, 0).all()


def test_make_splits_test_city_and_no_leakage():
    tiles = pd.concat([_grid("r.tif"), _grid("indiana.tif", n=3, city="indiana")])
    out = make_splits(tiles, {"indiana"}, CFG)
    assert set(out.loc[out["city"] == "indiana", "split"]) == {"test"}
    assert "test" not in set(out.loc[out["city"] != "indiana", "split"])
    assert (out["split"] == "val").any() and (out["split"] == "train").any()
    # no train tile shares pixels with a val tile
    dev = out[out["city"] != "indiana"]
    hit = overlaps_val(dev[dev["split"].isin(["train", "val"])], dev["split"] == "val")
    assert not hit[dev["split"] == "train"].any()
    # train keeps at most 20% negatives; val keeps all of its tiles
    train = out[out["split"] == "train"]
    assert (train["instances"] == 0).mean() <= 0.2 + 1e-9
    assert set(out.loc[out["reason"] == "negative_cap", "split"]) <= {"unused"}


def test_split_cost_is_zero_at_target():
    t = pd.DataFrame({"split": ["train"] * 3 + ["val"], "reason": "", "n_0": [1, 1, 1, 1],
                      "instances": [1, 1, 1, 1]})
    assert np.isclose(split_cost(t, 0.25, 1.0), 0.0)
    t.loc[0, ["split", "reason"]] = ["unused", "overlaps_val"]
    assert np.isclose(split_cost(t, 0.25, 1.0), 0.25)
