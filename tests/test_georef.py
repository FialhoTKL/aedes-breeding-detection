import numpy as np
import pytest
from affine import Affine
from pyproj import Transformer

from aedes.georef import (
    boxes_to_lonlat,
    boxes_to_raster_pixels,
    geodesic_area_m2,
    lonlat_polygons,
    map_to_pixel,
    pixel_to_map,
)

T = Affine(0.05, 0, 451200.0, 0, -0.05, 7558360.0)  # 5 cm, SIRGAS 2000 / UTM 22S
CRS = "EPSG:31982"


def test_pixel_to_map_uses_pixel_corners_and_inverts():
    x, y = pixel_to_map(T, [0, 20], [0, 40])
    assert np.allclose(x, [451200.0, 451201.0]) and np.allclose(y, [7558360.0, 7558358.0])
    c, r = map_to_pixel(T, x, y)
    assert np.allclose(c, [0, 20]) and np.allclose(r, [0, 40])


def test_boxes_to_lonlat_centre_and_area():
    boxes = np.array([[100, 200, 120, 220]])           # 20 x 20 px = 1 m x 1 m
    geo = boxes_to_lonlat(boxes, T, CRS)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(451205.5, 7558349.5)
    assert geo["lon"][0] == pytest.approx(lon, abs=1e-9) and geo["lat"][0] == pytest.approx(lat, abs=1e-9)
    area = geodesic_area_m2(lonlat_polygons(geo["corner_lon"], geo["corner_lat"]))
    assert area[0] == pytest.approx(1.0, rel=0.003)    # UTM scale factor < 0.1% here


def test_boxes_to_raster_pixels_between_grids():
    boxes = np.array([[10.0, 10.0, 30.0, 50.0]])
    assert np.allclose(boxes_to_raster_pixels(boxes, T, CRS, T, CRS), boxes)
    coarse = Affine(0.10, 0, 451200.0, 0, -0.10, 7558360.0)  # same area at 10 cm
    assert np.allclose(boxes_to_raster_pixels(boxes, T, CRS, coarse, CRS), boxes / 2)
