from pyproj import CRS

from aedes.resample import gdalwarp_args, raster_crs_and_center, safe_stem, target_crs, utm_crs_for


def test_safe_stem_strips_accents_and_case():
    assert safe_stem("data/raw/ORTO_ÁREA_D4.tif") == "orto_area_d4"
    assert safe_stem("Orto_ParoquiaPP.tif") == "orto_paroquiapp"


def test_utm_zone_sirgas():
    assert utm_crs_for(-51.37, -22.12).to_epsg() == 31982  # Presidente Prudente, 22S
    assert utm_crs_for(-45.0, -12.1).to_epsg() == 31983  # Barreiras, 23S


def test_target_crs_keeps_projected_and_reprojects_geographic():
    assert target_crs(CRS.from_epsg(31983), (-45.0, -12.1)).to_epsg() == 31983
    assert target_crs(CRS.from_epsg(4326), (-51.37, -22.12)).to_epsg() == 31982


def test_gdalwarp_args():
    args = gdalwarp_args("in.ecw", "out.tif", 0.05, "lanczos", CRS.from_epsg(31982))
    assert args[0] == "gdalwarp"
    assert args[args.index("-tr") + 1 : args.index("-tr") + 3] == ["0.05", "0.05"]
    assert args[args.index("-t_srs") + 1] == "EPSG:31982"
    assert "-tap" in args and "-dstalpha" in args
    assert args[-2:] == ["in.ecw", "out.tif"]


def test_raster_crs_and_center_from_gdalinfo_json():
    info = {
        "coordinateSystem": {"wkt": CRS.from_epsg(4326).to_wkt()},
        "wgs84Extent": {
            "type": "Polygon",
            "coordinates": [[[-52, -22], [-52, -23], [-51, -23], [-51, -22], [-52, -22]]],
        },
    }
    crs, (lon, lat) = raster_crs_and_center(info)
    assert crs.is_geographic
    assert (lon, lat) == (-51.5, -22.5)


def test_original_gsd_m_projected_and_geographic():
    from aedes.metadata import original_gsd_m

    ring = [[-51.37, -22.12], [-51.37, -22.13], [-51.36, -22.13], [-51.36, -22.12], [-51.37, -22.12]]
    utm = {"coordinateSystem": {"wkt": CRS.from_epsg(31982).to_wkt()}, "wgs84Extent": {"coordinates": [ring]},
           "geoTransform": [451200.0, 0.0305, 0.0, 7558359.0, 0.0, -0.0305]}
    assert original_gsd_m(utm) == 0.0305
    geo = {"coordinateSystem": {"wkt": CRS.from_epsg(4326).to_wkt()}, "wgs84Extent": {"coordinates": [ring]},
           "geoTransform": [-51.37, 3.168e-7, 0.0, -22.12, 0.0, -2.95e-7]}
    assert abs(original_gsd_m(geo) - 0.0326) < 0.001  # Orto_PP: ~3.3 cm


def test_excluded_stems(tmp_path):
    from aedes.resample import excluded_stems

    csv = tmp_path / "metadata.csv"
    csv.write_text(
        "raster_file,city,site,split\n"
        "Orto_Descartada.tif,descartada,geral,excluded\n"
        "Rio_Claro.tif,rio-claro,geral,\n",
        encoding="utf-8",
    )
    assert excluded_stems(csv) == {"orto_descartada"}
    assert excluded_stems(tmp_path / "missing.csv") == set()
    # optional local list next to metadata.csv (not versioned)
    (tmp_path / "excluded_rasters.txt").write_text("# local list\nOutra Ortofoto.tif\n\n", encoding="utf-8")
    assert excluded_stems(csv) == {"orto_descartada", "outra_ortofoto"}


def test_split_stems(tmp_path):
    from aedes.resample import split_stems

    csv = tmp_path / "metadata.csv"
    csv.write_text(
        "raster_file,city,site,split\n"
        "Indiana_ortofoto_4cm_RGB-001.tif,indiana,geral,test\n"
        "Rio_Claro.tif,rio-claro,geral,\n",
        encoding="utf-8",
    )
    assert split_stems(csv, "test") == {"indiana_ortofoto_4cm_rgb_001"}
    assert split_stems(csv, "excluded") == set()
