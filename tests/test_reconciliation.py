"""Tests for 2-way/3-way reconciliation, formatting vs genuine mismatch, and KPI accuracy."""

from __future__ import annotations

import pandas as pd

from src.analyzer import run_reconciliation
from src.cleaner import NormalizationConfig
from src.field_mapping import (
    SystemMapping,
    auto_suggest_mapping,
    export_mapping_template,
    import_mapping_template,
)
from src.spatial import SpatialConfig


def _make_df(rows: list[dict[str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in df.columns:
        df[c] = df[c].astype(str)
    df["_source_file"] = "test.csv"
    df["_source_row"] = range(1, len(df) + 1)
    return df


def test_three_way_reconciliation_scenarios():
    gis_df = _make_df(
        [
            {"SERIAL_NO": "WM-1", "HCN": "1001", "PARCEL": "P-1"},       # Fully matched
            {"SERIAL_NO": "WM-2", "HCN": "1002", "PARCEL": "P-2"},       # Missing in C2M
            {"SERIAL_NO": "WM-3", "HCN": "1003", "PARCEL": "P-3"},       # Genuine HCN mismatch in C2M
            {"SERIAL_NO": "WM-4", "HCN": "1004", "PARCEL": "P-4"},       # Genuine Parcel mismatch in WMS
            {"SERIAL_NO": "00105", "HCN": "0055", "PARCEL": "p-5 "},     # Formatting-only diff in C2M
            {"SERIAL_NO": "WM-6", "HCN": "1006", "PARCEL": "P-6"},       # Missing HCN in C2M -> Missing Attribute
            {"SERIAL_NO": "WM-7", "HCN": "1007", "PARCEL": "P-7"},       # Both HCN & Parcel mismatch
            {"SERIAL_NO": "", "HCN": "9999", "PARCEL": "P-99"},          # Blank serial -> Data Quality only
        ]
    )
    wms_df = _make_df(
        [
            {"METER_SERIAL": "WM-1", "CONN": "1001", "PLOT": "P-1"},
            {"METER_SERIAL": "WM-2", "CONN": "1002", "PLOT": "P-2"},
            {"METER_SERIAL": "WM-3", "CONN": "1003", "PLOT": "P-3"},
            {"METER_SERIAL": "WM-4", "CONN": "1004", "PLOT": "P-999"},
            {"METER_SERIAL": "00105", "CONN": "55", "PLOT": "P-5"},
            {"METER_SERIAL": "WM-6", "CONN": "1006", "PLOT": "P-6"},
            {"METER_SERIAL": "WM-7", "CONN": "1007", "PLOT": "P-7"},
            {"METER_SERIAL": "WM-ONLY-WMS", "CONN": "2001", "PLOT": "P-200"},
        ]
    )
    c2m_df = _make_df(
        [
            {"METER_NUMBER": "WM-1", "HCN_CODE": "1001", "PROP_ID": "P-1"},
            {"METER_NUMBER": "WM-3", "HCN_CODE": "8888", "PROP_ID": "P-3"},
            {"METER_NUMBER": "WM-4", "HCN_CODE": "1004", "PROP_ID": "P-4"},
            {"METER_NUMBER": " 105 ", "HCN_CODE": "55", "PROP_ID": "P-5"},
            {"METER_NUMBER": "WM-6", "HCN_CODE": "", "PROP_ID": "P-6"},
            {"METER_NUMBER": "WM-7", "HCN_CODE": "7777", "PROP_ID": "P-777"},
            {"METER_NUMBER": "WM-ONLY-C2M", "HCN_CODE": "3001", "PROP_ID": "P-300"},
        ]
    )

    mappings = {
        "GIS": SystemMapping(Serial_Number="SERIAL_NO", HCN="HCN", Parcel_ID="PARCEL"),
        "WMS": SystemMapping(Serial_Number="METER_SERIAL", HCN="CONN", Parcel_ID="PLOT"),
        "C2M": SystemMapping(Serial_Number="METER_NUMBER", HCN="HCN_CODE", Parcel_ID="PROP_ID"),
    }

    res = run_reconciliation(
        {"GIS": gis_df, "WMS": wms_df, "C2M": c2m_df},
        mappings,
        NormalizationConfig(trim_whitespace=True, case_insensitive=True, strip_leading_zeros=True),
        SpatialConfig(),
    )

    m = res.master_df.set_index("Norm_Serial")

    # 9 unique non-blank serials (WM-1..4, 105, WM-6, WM-7, WM-ONLY-WMS, WM-ONLY-C2M)
    assert res.kpis["total_unique_meters"] == 9
    assert res.kpis["blank_serial_rows"] == 1
    assert m.loc["WM-1", "Overall_Status"] == "Fully Matched"
    assert m.loc["WM-2", "Overall_Status"] == "Missing in C2M"
    assert m.loc["WM-3", "Overall_Status"] == "HCN Mismatch"
    assert m.loc["WM-4", "Overall_Status"] == "Parcel ID Mismatch"
    assert m.loc["105", "Overall_Status"] == "Formatting Difference Only"
    assert m.loc["WM-6", "Overall_Status"] == "Missing Attribute"
    assert m.loc["WM-6", "HCN_Status"] == "Missing Attribute"
    assert m.loc["WM-7", "Overall_Status"] == "HCN and Parcel ID Mismatch"
    assert m.loc["WM-ONLY-WMS", "Overall_Status"] == "Missing in Multiple Systems"
    assert m.loc["WM-ONLY-C2M", "Overall_Status"] == "Missing in Multiple Systems"

    # Zero double-counting check: fully_matched + requiring_review == total_unique_meters
    assert res.kpis["fully_matched"] + res.kpis["requiring_review"] == res.kpis["total_unique_meters"]
    assert res.kpis["fully_matched"] == 1

    # Directed gaps
    assert len(res.pairwise_gaps["GIS_Not_In_C2M"]) == 1
    assert len(res.pairwise_gaps["C2M_Not_In_GIS"]) == 1


def test_two_way_reconciliation_and_mapping_templates():
    gis_df = _make_df([{"SERIAL_NO": "A1", "HCN": "H1", "PARCEL_ID": "P1"}])
    c2m_df = _make_df([{"METER_NUMBER": "A1", "HCN_CODE": "H1", "PROPERTY_ID": "P1"}])

    g_map, _ = auto_suggest_mapping(list(gis_df.columns))
    c_map, _ = auto_suggest_mapping(list(c2m_df.columns))
    assert g_map.Serial_Number == "SERIAL_NO"
    assert c_map.Serial_Number == "METER_NUMBER"
    assert c_map.HCN == "HCN_CODE"
    assert c_map.Parcel_ID == "PROPERTY_ID"

    tmpl_json = export_mapping_template({"GIS": g_map, "C2M": c_map})
    restored = import_mapping_template(tmpl_json)
    assert restored["C2M"].Parcel_ID == "PROPERTY_ID"

    res = run_reconciliation(
        {"GIS": gis_df, "C2M": c2m_df},
        restored,
        NormalizationConfig(),
        SpatialConfig(),
    )
    assert res.active_systems == ["GIS", "C2M"]
    assert res.kpis["fully_matched"] == 1


def test_two_pass_meter_replacement_account_chain_dma_and_consensus():
    gis_df = _make_df(
        [
            # 1. Meter replacement: GIS has old serial, C2M+WMS have new serial, same HCN+Parcel
            {
                "SERIALNUMBER": "63993554",
                "HCN": "3031801078001",
                "PARCELID": "40026073",
                "DMANAME": "AZI-14",
                "DMZNAME": "AZZ",
                "ASSETSTATUS": "Active",
            },
            # 2. 2-of-3 consensus Parcel fix + DMA mismatch in GIS
            {
                "SERIALNUMBER": "62103532",
                "HCN": "3032100144000",
                "PARCELID": "40045740",
                "DMANAME": "WRONG-DMA",
                "DMZNAME": "AZZ",
                "ASSETSTATUS": "Active",
            },
            # 3. Contested full match (duplicated serial in GIS)
            {
                "SERIALNUMBER": "71072354",
                "HCN": "306820420374",
                "PARCELID": "40669131",
                "DMANAME": "WAD-01",
                "DMZNAME": "SHZ",
                "ASSETSTATUS": "Active",
            },
            {
                "SERIALNUMBER": "71072354",
                "HCN": "306820420374",
                "PARCELID": "40669131",
                "DMANAME": "WAD-01",
                "DMZNAME": "SHZ",
                "ASSETSTATUS": "Active",
            },
            # 4. Active GIS-matched vs Account-chain WMS link
            {
                "SERIALNUMBER": "88728482",
                "HCN": "304296109700",
                "PARCELID": "40222786",
                "DMANAME": "BAD-02",
                "DMZNAME": "SHZ",
                "ASSETSTATUS": "Active",
            },
        ]
    )
    c2m_df = _make_df(
        [
            {
                "METER_ID": "90724490",
                "HCN": "3031801078001",
                "PARCEL_ID": "40026073",
                "ACCOUNT_ID": "3792110004",
                "DISTRICT_METERING_AREA": "AZI-14",
                "DISTRICT_METERING_ZONE": "AZZ",
                "C2M_CUSTOMER_STATUS": "ACTIVE",
            },
            {
                "METER_ID": "62103532",
                "HCN": "3032100144000",
                "PARCEL_ID": "40049999",  # C2M wrong parcel; GIS+WMS agree
                "ACCOUNT_ID": "3793600004",
                "DISTRICT_METERING_AREA": "AZI-09",
                "DISTRICT_METERING_ZONE": "AZZ",
                "C2M_CUSTOMER_STATUS": "ACTIVE",
            },
            {
                "METER_ID": "71072354",
                "HCN": "306820420374",
                "PARCEL_ID": "40669131",
                "ACCOUNT_ID": "3799900001",
                "DISTRICT_METERING_AREA": "WAD-01",
                "DISTRICT_METERING_ZONE": "SHZ",
                "C2M_CUSTOMER_STATUS": "ACTIVE",
            },
            {
                "METER_ID": "88728482",
                "HCN": "304296109700",
                "PARCEL_ID": "40222786",
                "ACCOUNT_ID": "4296109700",
                "DISTRICT_METERING_AREA": "BAD-02",
                "DISTRICT_METERING_ZONE": "SHZ",
                "C2M_CUSTOMER_STATUS": "ACTIVE",
            },
        ]
    )
    wms_df = _make_df(
        [
            {
                "METER_NUMBER": "90724490",
                "CCB_HCN": "3031801078001",
                "CCB_PARCEL_ID": "40026073",
                "ACCOUNT_ID": "3792110004",
                "DMANAME": "AZI-14",
                "DMZNAME": "AZZ",
            },
            {
                "METER_NUMBER": "62103532",
                "CCB_HCN": "3032100144000",
                "CCB_PARCEL_ID": "40045740",
                "ACCOUNT_ID": "3793600004",
                "DMANAME": "AZI-09",
                "DMZNAME": "AZZ",
            },
            {
                "METER_NUMBER": "71072354",
                "CCB_HCN": "306820420374",
                "CCB_PARCEL_ID": "40669131",
                "ACCOUNT_ID": "3799900001",
                "DMANAME": "WAD-01",
                "DMZNAME": "SHZ",
            },
            # Linked to C2M via ACCOUNT_ID even though WMS serial differs & isn't in GIS/C2M serials
            {
                "METER_NUMBER": "OLD-WMS-SER",
                "CCB_HCN": "304296109700",
                "CCB_PARCEL_ID": "40222786",
                "ACCOUNT_ID": "4296109700",
                "DMANAME": "BAD-02",
                "DMZNAME": "SHZ",
            },
        ]
    )

    # Verify auto_suggest_mapping handles real Madinah COMP column names automatically
    g_map, _ = auto_suggest_mapping(list(gis_df.columns))
    c_map, _ = auto_suggest_mapping(list(c2m_df.columns))
    w_map, _ = auto_suggest_mapping(list(wms_df.columns))
    assert g_map.Serial_Number == "SERIALNUMBER"
    assert g_map.DMA == "DMANAME"
    assert c_map.Serial_Number == "METER_ID"
    assert c_map.DMA == "DISTRICT_METERING_AREA"
    assert c_map.Account_ID == "ACCOUNT_ID"
    assert w_map.Serial_Number == "METER_NUMBER"
    assert w_map.HCN == "CCB_HCN"

    res = run_reconciliation(
        {"GIS": gis_df, "WMS": wms_df, "C2M": c2m_df},
        {"GIS": g_map, "WMS": w_map, "C2M": c_map},
        NormalizationConfig(),
        SpatialConfig(),
    )

    assert res.kpis["total_unique_meters"] == 4
    m = res.master_df.set_index("GIS_Serial")

    # Meter 1: Matched via HCN+Parcel Fallback -> Serial Mismatch Only
    assert m.loc["63993554", "Match_Method"] == "HCN + Parcel Fallback"
    assert m.loc["63993554", "Overall_Status"] == "Serial Mismatch Only (Meter Replacement)"
    assert m.loc["63993554", "C2M_Serial"] == "90724490"

    # Meter 2: Consensus Parcel Fix (GIS+WMS agree -> Update C2M) + DMA Fix (C2M+WMS agree -> Update GIS)
    assert "Update C2M" in m.loc["62103532", "Suggested_Parcel_Fix"]
    assert "40045740" in m.loc["62103532", "Suggested_Parcel_Fix"]
    assert "Update GIS" in m.loc["62103532", "Suggested_DMA_Fix"]
    assert "AZI-09" in m.loc["62103532", "Suggested_DMA_Fix"]

    # Meter 3: Contested Full Match
    assert m.loc["71072354", "Overall_Status"] == "Contested Full Match (Duplicate in Source)"

    # Meter 4: Account_ID Chain linked WMS into GIS+C2M row
    assert m.loc["88728482", "Match_Method"] == "Account_ID Chain"
    assert bool(m.loc["88728482", "In_WMS"]) is True
    assert m.loc["88728482", "Priority_Tier"] == "High (Active Meter)"

