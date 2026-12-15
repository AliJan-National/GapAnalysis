"""Tests for Pivot Engine, Multi-Sheet Excel Exporter, and Executive PDF Exporter."""

from __future__ import annotations

import io

import openpyxl

from src.analyzer import run_reconciliation
from src.cleaner import NormalizationConfig
from src.excel_exporter import generate_excel_report
from src.pdf_exporter import generate_pdf_report
from src.pivot_engine import build_pivot_table
from src.sample_data import generate_sample_madinah_datasets
from src.spatial import SpatialConfig


def test_end_to_end_sample_excel_and_pdf_exports():
    dfs, mappings = generate_sample_madinah_datasets(n_base=80, seed=7)
    res = run_reconciliation(
        dfs, mappings, NormalizationConfig(), SpatialConfig()
    )

    custom_piv = build_pivot_table(
        res.master_df,
        rows=["Overall_Status"],
        columns=["Presence_Combo"],
        values="Serial_Number",
        aggfunc="count",
    )
    assert not custom_piv.empty

    xlsx_bytes = generate_excel_report(res, custom_pivot=custom_piv)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    sheet_names = wb.sheetnames
    assert "01_Executive_Summary" in sheet_names
    assert "02_Pivot_Analysis" in sheet_names
    assert "03_Master_Pivot_Data" in sheet_names
    assert "04_Master_Reconciliation" in sheet_names
    assert "11_HCN_Mismatches" in sheet_names
    assert "13_Duplicate_Records" in sheet_names
    assert "14_Data_Quality_Issues" in sheet_names
    assert "15_Spatial_Discrepancies" in sheet_names
    assert "17_Serial_Mismatches" in sheet_names
    assert "18_DMA_DMZ_Mismatches" in sheet_names
    assert len(wb["03_Master_Pivot_Data"].tables) == 1

    # Validate OOXML integrity (no invalid cellIs/containsText or NaN values)
    import re
    import zipfile
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        for name in zf.namelist():
            if name.endswith(".xml"):
                raw = zf.read(name)
                ET.fromstring(raw)
                txt = raw.decode("utf-8", errors="replace")
                assert 'operator="containsText"' not in txt or 'type="cellIs"' not in txt
                assert not re.search(r"<v>(?:NaN|inf|-inf|INF|-INF)</v>", txt)

    pdf_bytes = generate_pdf_report(
        res,
        uploaded_file_names={"GIS": ["Sample_GIS.csv"], "WMS": ["Sample_WMS.csv"], "C2M": ["Sample_C2M.csv"]},
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
