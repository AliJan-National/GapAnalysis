"""Tests for spatial QC checks, Madinah bounds, coincident points, and distance thresholds."""

from __future__ import annotations

import pandas as pd

from src.analyzer import run_reconciliation
from src.cleaner import NormalizationConfig
from src.field_mapping import SystemMapping
from src.spatial import SpatialConfig


def test_spatial_qc_and_cross_system_distances():
    gis_df = pd.DataFrame(
        {
            "SERIAL_NO": ["M-OK", "M-WARN", "M-INV", "M-ZERO", "M-OOB", "M-COIN1", "M-COIN2"],
            "HCN": ["1", "2", "3", "4", "5", "6", "7"],
            "X_UTM37N": ["561800", "561900", "562000", "0", "200000", "562500.0", "562500.0"],
            "Y_UTM37N": ["2706600", "2706700", "2706800", "0", "2000000", "2707000.0", "2707000.0"],
            "_source_file": ["gis.csv"] * 7,
            "_source_row": list(range(1, 8)),
        }
    )
    wms_df = pd.DataFrame(
        {
            "METER_SERIAL": ["M-OK", "M-WARN", "M-INV", "M-ZERO", "M-OOB", "M-COIN1", "M-COIN2"],
            "CONNECTION_NO": ["1", "2", "3", "4", "5", "6", "7"],
            # M-OK = 0.5m diff (Acceptable), M-WARN = 3.0m diff (Warning), M-INV = 12.0m diff (Requires Investigation)
            "X_COORD": ["561800.5", "561903.0", "562012.0", "561810", "561820", "562500.0", "562500.0"],
            "Y_COORD": ["2706600.0", "2706700.0", "2706800.0", "2706610", "2706620", "2707000.0", "2707000.0"],
            "_source_file": ["wms.csv"] * 7,
            "_source_row": list(range(1, 8)),
        }
    )
    mappings = {
        "GIS": SystemMapping(Serial_Number="SERIAL_NO", HCN="HCN", X_Coord="X_UTM37N", Y_Coord="Y_UTM37N"),
        "WMS": SystemMapping(Serial_Number="METER_SERIAL", HCN="CONNECTION_NO", X_Coord="X_COORD", Y_Coord="Y_COORD"),
    }

    res = run_reconciliation(
        {"GIS": gis_df, "WMS": wms_df},
        mappings,
        NormalizationConfig(),
        SpatialConfig(acceptable_dist_m=1.0, warning_dist_m=5.0),
    )

    assert res.cross_system_spatial_possible is True
    m = res.master_df.set_index("Norm_Serial")
    assert m.loc["M-OK", "Coord_Diff_Status"] == "Acceptable"
    assert m.loc["M-OK", "Overall_Status"] == "Fully Matched"
    assert m.loc["M-WARN", "Coord_Diff_Status"] == "Warning"
    assert m.loc["M-INV", "Coord_Diff_Status"] == "Requires Investigation"
    assert m.loc["M-ZERO", "Overall_Status"] == "Coordinate Discrepancy"
    assert m.loc["M-OOB", "Overall_Status"] == "Coordinate Discrepancy"

    issues_str = " | ".join(res.spatial_discrepancies_df["Spatial_Issue"].tolist())
    assert "Zero Coordinates" in issues_str
    assert "Outside Madinah Bounding Box" in issues_str
    assert "Coincident / Duplicate Location" in issues_str


def test_single_spatial_system_graceful_skip():
    gis_df = pd.DataFrame(
        {
            "SERIAL_NO": ["M-1"],
            "X_UTM37N": ["561800"],
            "Y_UTM37N": ["2706600"],
            "_source_file": ["gis.csv"],
            "_source_row": [1],
        }
    )
    c2m_df = pd.DataFrame(
        {
            "METER_NUMBER": ["M-1"],
            "_source_file": ["c2m.csv"],
            "_source_row": [1],
        }
    )
    mappings = {
        "GIS": SystemMapping(Serial_Number="SERIAL_NO", X_Coord="X_UTM37N", Y_Coord="Y_UTM37N"),
        "C2M": SystemMapping(Serial_Number="METER_NUMBER"),
    }
    res = run_reconciliation(
        {"GIS": gis_df, "C2M": c2m_df},
        mappings,
        NormalizationConfig(),
        SpatialConfig(),
    )
    assert res.cross_system_spatial_possible is False
    assert "skipped" in res.spatial_note.lower()
