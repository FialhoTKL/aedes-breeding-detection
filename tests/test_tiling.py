import cv2
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from aedes.tiling import (
    RasterInfo,
    indexed_rasters,
    main,
    parse_tile_name,
    parse_transform,
    tile_name,
    tile_offsets,
    tile_raster,
    update_index,
    valid_mask,
)

CFG = {"tile_size": 64, "overlap": 0.2, "background_tolerance": 6, "min_valid_fraction": 0.5}


def test_tile_offsets_cover_raster_and_end_aligned():
    offs = tile_offsets(3000, 1024, 0.2)
    assert offs[0] == 0 and offs[-1] == 3000 - 1024
    assert all(b - a <= 819 for a, b in zip(offs, offs[1:]))
    assert tile_offsets(500, 1024, 0.2) == [0]
    assert tile_offsets(1024, 1024, 0.2) == [0]


def test_tile_name_roundtrip():
    name = tile_name("alvares-machado-igreja", "20250310", 4096, 2048)
    assert name == "alvares-machado-igreja_20250310_x4096_y2048.png"
    assert parse_tile_name(name) == {
        "prefix": "alvares-machado-igreja", "date": "20250310", "x_off": 4096, "y_off": 2048,
    }


def test_valid_mask_background_and_alpha():
    rgba = np.full((4, 2, 2), 120, np.uint8)
    rgba[:3, 0, 0] = 252  # lossy near-white ECW border
    rgba[:3, 0, 1] = 0  # black fill
    rgba[3, 1, 0] = 0  # transparent
    assert valid_mask(rgba, 6).tolist() == [[False, False], [False, True]]


@pytest.fixture
def raster(tmp_path):
    """150x130 RGBA raster in UTM 22S with a transparent strip on the right."""
    rng = np.random.default_rng(0)
    data = rng.integers(20, 230, size=(4, 130, 150), dtype=np.uint8)
    data[3] = 255
    data[3, :, 120:] = 0
    path = tmp_path / "orto_test.tif"
    transform = from_origin(451200.35, 7558359.55, 0.05, 0.05)
    profile = dict(driver="GTiff", width=150, height=130, count=4, dtype="uint8",
                   crs="EPSG:31982", transform=transform)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path, data


def test_tile_raster_and_georeference_from_name(raster, tmp_path):
    path, data = raster
    info = RasterInfo(str(path), "prudente", "pp", "00000000")
    out = tmp_path / "tiles"
    index = update_index(out / "index.csv", tile_raster(info, out, CFG, workers=1))

    # x offsets 0, 51, 86; the tile at x=86 is half transparent (valid 34/64 > 0.5) -> kept
    assert sorted(index["x_off"].unique()) == [0, 51, 86]
    assert sorted(index["y_off"].unique()) == [0, 51, 66]

    with rasterio.open(path) as src:
        for row in index.itertuples():
            meta = parse_tile_name(row.tile)
            assert (meta["x_off"], meta["y_off"]) == (row.x_off, row.y_off)
            img = cv2.imread(str(out / row.image_path))[:, :, ::-1]
            y, x = meta["y_off"], meta["x_off"]
            np.testing.assert_array_equal(img.transpose(2, 0, 1), data[:3, y : y + 64, x : x + 64])

            # Pixel (col=10, row=20) of the tile -> map coordinate via name + index transform
            t = parse_transform(row.transform)
            px = t @ (meta["x_off"] + 10 + 0.5, meta["y_off"] + 20 + 0.5)
            assert px == pytest.approx(src.xy(meta["y_off"] + 20, meta["x_off"] + 10))


def test_update_index_replaces_rows_of_same_raster(tmp_path):
    a = pd.DataFrame({"tile": ["a_1"], "source_raster": ["r1.tif"], "flight_date": ["00000000"]})
    b = pd.DataFrame({"tile": ["b_1"], "source_raster": ["r2.tif"], "flight_date": ["00000000"]})
    update_index(tmp_path / "i.csv", a)
    update_index(tmp_path / "i.csv", b)
    out = update_index(tmp_path / "i.csv", a.assign(tile="a_2"))
    assert out["tile"].tolist() == ["a_2", "b_1"]


def test_tiling_skips_rasters_already_indexed(raster, tmp_path):
    """Filling flight_date later must not rename tiles that may already have labels."""
    path, _ = raster
    cfg = tmp_path / "pre.yaml"
    cfg.write_text("tile_size: 64\noverlap: 0.2\nbackground_tolerance: 6\nmin_valid_fraction: 0.5\n")
    meta = tmp_path / "metadata.csv"
    header = "raster_file,city,site,flight_date,gsd_original_cm,crs,sensor,area_km2,source,license,split\n"
    meta.write_text(header + "orto_test.tif,prudente,pp,,5,,,,,,\n", encoding="utf-8")
    out = tmp_path / "tiles"
    args = ["--input", str(path), "--out", str(out), "--config", str(cfg), "--metadata", str(meta), "--workers", "1"]
    main(args)
    first = pd.read_csv(out / "index.csv")["tile"].tolist()
    assert indexed_rasters(out / "index.csv") == {"orto_test.tif"}
    assert all("_00000000_" in t for t in first)

    meta.write_text(header + "orto_test.tif,prudente,pp,2023-01-15,5,,,,,,\n", encoding="utf-8")
    main(args)                                                     # skipped: names unchanged
    assert pd.read_csv(out / "index.csv")["tile"].tolist() == first
    main(args + ["--retile"])                                      # explicit: names carry the date
    assert all("_20230115_" in t for t in pd.read_csv(out / "index.csv")["tile"])
    assert indexed_rasters(tmp_path / "missing.csv") == set()
