"""Pixel <-> map coordinates and reprojection of detection boxes.

Boxes are (N, 4) arrays of continuous pixel coordinates (x_min, y_min, x_max, y_max) in a raster
with an affine transform: pixel (0, 0) is the upper-left corner of the first pixel, so transform *
(col, row) gives the map coordinates of that corner (not of a pixel centre). Areas are geodesic
(WGS84 ellipsoid), so they are correct in m² whatever the raster CRS.
"""

import numpy as np
from affine import Affine
from pyproj import CRS, Geod, Transformer
from shapely.geometry import Polygon

WGS84 = CRS.from_epsg(4326)
_GEOD = Geod(ellps="WGS84")


def pixel_to_map(transform: Affine, cols, rows) -> tuple[np.ndarray, np.ndarray]:
    """Map coordinates of continuous pixel positions (works for rotated transforms too)."""
    cols, rows = np.asarray(cols, dtype=float), np.asarray(rows, dtype=float)
    t = transform
    return t.a * cols + t.b * rows + t.c, t.d * cols + t.e * rows + t.f


def map_to_pixel(transform: Affine, xs, ys) -> tuple[np.ndarray, np.ndarray]:
    """Continuous pixel positions (col, row) of map coordinates."""
    return pixel_to_map(~transform, xs, ys)


def box_corners(boxes) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4) cols and rows of each box's corners, clockwise from the upper-left."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    cols = b[:, [0, 2, 2, 0]]
    rows = b[:, [1, 1, 3, 3]]
    return cols, rows


def reproject_xy(xs, ys, src_crs, dst_crs) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates from src_crs to dst_crs (x = easting/longitude, y = northing/latitude)."""
    src_crs, dst_crs = CRS.from_user_input(src_crs), CRS.from_user_input(dst_crs)
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    if src_crs == dst_crs:
        return xs, ys
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    out_x, out_y = tr.transform(xs.ravel(), ys.ravel())
    return np.asarray(out_x).reshape(xs.shape), np.asarray(out_y).reshape(ys.shape)


def boxes_to_lonlat(boxes, transform: Affine, crs) -> dict[str, np.ndarray]:
    """Corner and centroid coordinates in WGS84 for pixel boxes of a georeferenced raster.

    Returns lon/lat of the four corners ((N, 4) each) and of the box centre ((N,) each).
    """
    cols, rows = box_corners(boxes)
    x, y = pixel_to_map(transform, cols, rows)
    lon, lat = reproject_xy(x, y, crs, WGS84)
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    cx, cy = pixel_to_map(transform, (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2)
    clon, clat = reproject_xy(cx, cy, crs, WGS84)
    return {"corner_lon": lon, "corner_lat": lat, "lon": clon, "lat": clat}


def lonlat_polygons(corner_lon: np.ndarray, corner_lat: np.ndarray) -> list[Polygon]:
    return [Polygon(zip(lo, la)) for lo, la in zip(corner_lon, corner_lat)]


def geodesic_area_m2(polygons: list[Polygon]) -> np.ndarray:
    """Area in m² of lon/lat polygons on the WGS84 ellipsoid."""
    return np.array([abs(_GEOD.geometry_area_perimeter(p)[0]) for p in polygons], dtype=float)


def boxes_to_raster_pixels(boxes, transform: Affine, crs, dst_transform: Affine, dst_crs) -> np.ndarray:
    """Pixel boxes of one raster grid expressed in another (e.g. 5 cm working grid -> input raster).

    Corners are mapped through map coordinates; the result is the axis-aligned bounding box in the
    destination grid (exact when both grids share CRS and orientation).
    """
    cols, rows = box_corners(boxes)
    x, y = pixel_to_map(transform, cols, rows)
    x, y = reproject_xy(x, y, crs, dst_crs)
    c, r = map_to_pixel(dst_transform, x, y)
    return np.stack([c.min(1), r.min(1), c.max(1), r.max(1)], axis=1)
