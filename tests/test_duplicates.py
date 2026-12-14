"""Tests for duplicate Serial/HCN/Parcel detection and 1-to-many cardinality conflicts."""

from __future__ import annotations

import pandas as pd

from src.analyzer import run_reconciliation
from src.cleaner import NormalizationConfig
from src.field_mapping import SystemMapping
from src.spatial import SpatialConfig


def test_duplicates_and_cardinality_conflicts():
    gis_df = pd.DataFrame(
        {
            "SERIAL_NO": ["S-1", "S-1", "S-2", "S-3"],
            "HCN": ["H-1", "H-2", "H-10", "H-10"],
            "PARCEL_ID": ["P-1", "P-2", "P-20", "P-20"],
            "_source_file": ["gis.csv"] * 4,
            "_source_row": [1, 2, 3, 4],
        }
    )
    c2m_df = pd.DataFrame(
        {
            "METER_NUMBER": ["S-1", "S-2", "S-3"],
            "HCN_CODE": ["H-1", "H-10", "H-10"],
            "PROPERTY_ID": ["P-1", "P-20", "P-20"],
            "_source_file": ["c2m.csv"] * 3,
            "_source_row": [1, 2, 3],
        }
    )
    mappings = {
        "GIS": SystemMapping(Serial_Number="SERIAL_NO", HCN="HCN", Parcel_ID="PARCEL_ID"),
        "C2M": SystemMapping(Serial_Number="METER_NUMBER", HCN="HCN_CODE", Parcel_ID="PROPERTY_ID"),
    }

    res = run_reconciliation(
        {"GIS": gis_df, "C2M": c2m_df},
        mappings,
        NormalizationConfig(),
        SpatialConfig(),
    )

    # Master reconciliation must still have exactly 3 unique meters (no Cartesian explosion)
    assert res.kpis["total_unique_meters"] == 3
    assert res.kpis["duplicate_serial_rows"] == 2

    dup_types = set(res.duplicates_df["Duplicate_Type"])
    assert "Duplicate Serial Number" in dup_types
    assert "Duplicate HCN" in dup_types
    assert "Duplicate Parcel ID" in dup_types

    card_types = set(res.cardinality_conflicts_df["Conflict_Type"])
    assert "One Serial -> Multiple HCNs" in card_types
    assert "One Serial -> Multiple Parcel IDs" in card_types
    assert "One HCN -> Multiple Serial Numbers" in card_types
