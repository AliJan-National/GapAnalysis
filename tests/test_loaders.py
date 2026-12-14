"""Tests for multi-format file ingestion, encoding/delimiter detection, and CRS extraction."""

from __future__ import annotations

import io
import os
import zipfile

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from src.loaders import (
    DataIngestionError,
    inspect_uploaded_file,
    load_dataframe_from_inspection,
)


def test_csv_cp1256_semicolon_and_leading_zeros(tmp_path):
    csv_path = tmp_path / "c2m_arabic.csv"
    content = "METER_NUMBER;HCN_CODE;AREA\n001234;009876;الحي الأول\n005678;001122;قباء\n"
    csv_path.write_bytes(content.encode("cp1256"))

    insp = inspect_uploaded_file(csv_path, "c2m_arabic.csv", str(tmp_path))
    assert insp.kind == "csv"
    assert insp.detected_delimiter == ";"

    df = load_dataframe_from_inspection(insp)
    assert df.loc[0, "METER_NUMBER"] == "001234"
    assert df.loc[0, "HCN_CODE"] == "009876"
    assert len(df) == 2


def test_excel_sheet_and_header_row_offset(tmp_path):
    xlsx_path = tmp_path / "wms_export.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        # Sheet 1 dummy
        pd.DataFrame({"Info": ["Report Banner"]}).to_excel(writer, sheet_name="Cover", index=False)
        # Sheet 2 with banner row above header (header on row 3 -> 1-based)
        raw_rows = pd.DataFrame(
            [
                ["WMS Water Meters Export", "", ""],
                ["Generated Today", "", ""],
                ["METER_SERIAL", "CONNECTION_NO", "PARCEL_NUMBER"],
                ["00042", "00700", "P-101"],
                ["00043", "00701", "P-102"],
            ]
        )
        raw_rows.to_excel(writer, sheet_name="Meters", index=False, header=False)

    insp = inspect_uploaded_file(xlsx_path, "wms_export.xlsx", str(tmp_path))
    assert insp.kind == "excel"
    assert "Meters" in insp.sheets

    df = load_dataframe_from_inspection(insp, sheet_name="Meters", header_row=3)
    assert list(df.columns[:3]) == ["METER_SERIAL", "CONNECTION_NO", "PARCEL_NUMBER"]
    assert df.loc[0, "METER_SERIAL"] == "00042"
    assert len(df) == 2


def test_geopackage_crs_and_coordinate_extraction(tmp_path):
    gpkg_path = tmp_path / "madinah_meters.gpkg"
    gdf = gpd.GeoDataFrame(
        {
            "SERIAL_NO": ["WM-1", "WM-2"],
            "HOUSE_CONN_NO": ["1001", "1002"],
        },
        geometry=[Point(561800.0, 2706600.0), None],
        crs="EPSG:32637",
    )
    gdf.to_file(gpkg_path, layer="water_meters", driver="GPKG", engine="pyogrio")

    insp = inspect_uploaded_file(gpkg_path, "madinah_meters.gpkg", str(tmp_path))
    assert insp.kind == "gpkg"
    assert any(l["name"] == "water_meters" for l in insp.layers)

    df = load_dataframe_from_inspection(insp, layer_name="water_meters")
    assert len(df) == 2
    assert bool(df.loc[0, "_geom_missing"]) is False
    assert bool(df.loc[1, "_geom_missing"]) is True
    assert 24.0 < float(df.loc[0, "_lat"]) < 25.5
    assert 39.0 < float(df.loc[0, "_lon"]) < 40.5


def test_shapefile_zip_missing_sidecar_and_valid(tmp_path):
    # Missing .shx/.dbf should raise DataIngestionError
    bad_zip = tmp_path / "bad_shp.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("meters.shp", b"dummy")
    with pytest.raises(DataIngestionError, match="missing required sidecar"):
        inspect_uploaded_file(bad_zip, "bad_shp.zip", str(tmp_path))

    # Valid shapefile zip
    shp_dir = tmp_path / "shp_src"
    shp_dir.mkdir()
    gdf = gpd.GeoDataFrame(
        {"SERIAL_NO": ["0099"]},
        geometry=[Point(561800.0, 2706600.0)],
        crs="EPSG:32637",
    )
    shp_file = shp_dir / "meters.shp"
    gdf.to_file(shp_file, engine="pyogrio")

    good_zip = tmp_path / "good_shp.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        for fn in os.listdir(shp_dir):
            zf.write(shp_dir / fn, arcname=fn)

    insp = inspect_uploaded_file(good_zip, "good_shp.zip", str(tmp_path))
    assert insp.kind == "shp"
    df = load_dataframe_from_inspection(insp)
    assert df.loc[0, "SERIAL_NO"] == "0099"


def test_empty_and_unsupported_files(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(DataIngestionError, match="empty"):
        inspect_uploaded_file(empty_csv, "empty.csv", str(tmp_path))

    bad_ext = tmp_path / "data.pdf"
    bad_ext.write_bytes(b"%PDF-1.4")
    with pytest.raises(DataIngestionError, match="Unsupported file format"):
        inspect_uploaded_file(bad_ext, "data.pdf", str(tmp_path))


def test_file_geodatabase_zip_and_geojson(tmp_path):
    # Create an OpenFileGDB folder, zip it, and ingest via .gdb.zip
    gdb_dir = tmp_path / "madinah.gdb"
    gdf = gpd.GeoDataFrame(
        {"SERIAL_NO": ["00077", "00078"], "HOUSE_CONN_NO": ["501", "502"]},
        geometry=[Point(561800.0, 2706600.0), Point(562000.0, 2706800.0)],
        crs="EPSG:32637",
    )
    gdf.to_file(gdb_dir, layer="Water_Meters", driver="OpenFileGDB", engine="pyogrio")

    gdb_zip = tmp_path / "madinah_gdb.zip"
    with zipfile.ZipFile(gdb_zip, "w") as zf:
        for root, _, files in os.walk(gdb_dir):
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, tmp_path)
                zf.write(full, arcname=rel)

    insp = inspect_uploaded_file(gdb_zip, "madinah_gdb.zip", str(tmp_path))
    assert insp.kind == "gdb"
    assert any(l["name"] == "Water_Meters" for l in insp.layers)

    df_gdb = load_dataframe_from_inspection(insp, layer_name="Water_Meters")
    assert df_gdb.loc[0, "SERIAL_NO"] == "00077"
    assert 24.0 < float(df_gdb.loc[0, "_lat"]) < 25.5

    # GeoJSON ingestion
    gj_path = tmp_path / "meters.geojson"
    gdf.to_crs("EPSG:4326").to_file(gj_path, driver="GeoJSON", engine="pyogrio")
    insp_gj = inspect_uploaded_file(gj_path, "meters.geojson", str(tmp_path))
    assert insp_gj.kind == "geojson"
    df_gj = load_dataframe_from_inspection(insp_gj)
    assert len(df_gj) == 2

