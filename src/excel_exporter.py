"""Multi-sheet, professionally styled Excel report generator using OpenPyXL."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from src.analyzer import ReconciliationResult
from src.pivot_engine import build_preset_pivots

HEADER_FILL = PatternFill("solid", fgColor="1B4F72")
SUBHEADER_FILL = PatternFill("solid", fgColor="2E86C1")
ZEBRA_FILL = PatternFill("solid", fgColor="F4F7FA")
GREEN_FILL = PatternFill("solid", fgColor="D4EFDF")
RED_FILL = PatternFill("solid", fgColor="FADBD8")
AMBER_FILL = PatternFill("solid", fgColor="FCF3CF")

HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=15, bold=True, color="1B4F72")
SUBTITLE_FONT = Font(name="Calibri", size=10, italic=True, color="475569")
SECTION_FONT = Font(name="Calibri", size=12, bold=True, color="1B4F72")
BODY_FONT = Font(name="Calibri", size=10, color="1E293B")
BOLD_FONT = Font(name="Calibri", size=10, bold=True, color="1E293B")

THIN_BORDER = Border(
    left=Side(style="thin", color="CBD5E1"),
    right=Side(style="thin", color="CBD5E1"),
    top=Side(style="thin", color="CBD5E1"),
    bottom=Side(style="thin", color="CBD5E1"),
)

MAX_EXCEL_ROWS = 1_048_570


def _safe_sheet_name(name: str) -> str:
    invalid = set('[]:*?/\\')
    cleaned = "".join("_" if ch in invalid else ch for ch in name)
    return cleaned[:31]


def _write_dataframe_sheet(
    wb: Workbook,
    sheet_name: str,
    df: pd.DataFrame,
    empty_message: str = "No records found in this category.",
    as_excel_table: bool = False,
    table_name: str = "MasterPivotTable",
    status_highlight_cols: Optional[set[str]] = None,
) -> None:
    ws = wb.create_sheet(title=_safe_sheet_name(sheet_name))
    ws.views.sheetView[0].showGridLines = True

    if df is None or df.empty:
        ws["A1"] = sheet_name
        ws["A1"].font = TITLE_FONT
        ws["A3"] = empty_message
        ws["A3"].font = SUBTITLE_FONT
        ws.column_dimensions["A"].width = 48
        return

    export_df = df.iloc[:MAX_EXCEL_ROWS].copy()
    cols = list(export_df.columns)

    # Header row
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=str(col_name))
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[1].height = 24

    # Body rows (fast tuple iteration)
    id_keywords = ("serial", "hcn", "parcel", "identifier", "key")
    is_id_col = [any(k in c.lower() for k in id_keywords) for c in cols]

    for r_idx, row_vals in enumerate(export_df.itertuples(index=False, name=None), start=2):
        zebra = r_idx % 2 == 1
        for c_idx, val in enumerate(row_vals, start=1):
            if pd.isna(val):
                clean_val = ""
            elif is_id_col[c_idx - 1]:
                clean_val = str(val)
            else:
                clean_val = val
            cell = ws.cell(row=r_idx, column=c_idx, value=clean_val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if is_id_col[c_idx - 1]:
                cell.number_format = "@"
            if zebra:
                cell.fill = ZEBRA_FILL

    last_row = len(export_df) + 1
    last_col_letter = get_column_letter(len(cols))

    ws.freeze_panes = "A2"
    if as_excel_table:
        tab = Table(displayName=table_name, ref=f"A1:{last_col_letter}{last_row}")
        style = TableStyleInfo(
            name="TableStyleMedium2",
            showFirstColumn=False,
            showLastColumn=False,
            showRowStripes=True,
            showColumnStripes=False,
        )
        tab.tableStyleInfo = style
        ws.add_table(tab)
    else:
        ws.auto_filter.ref = f"A1:{last_col_letter}{last_row}"

    # Conditional formatting for status columns
    if status_highlight_cols:
        for c_idx, col_name in enumerate(cols, start=1):
            if col_name in status_highlight_cols:
                col_letter = get_column_letter(c_idx)
                rng = f"{col_letter}2:{col_letter}{last_row}"
                ws.conditional_formatting.add(
                    rng,
                    CellIsRule(operator="equal", formula=['"Fully Matched"'], fill=GREEN_FILL),
                )
                ws.conditional_formatting.add(
                    rng,
                    CellIsRule(operator="equal", formula=['"Matched"'], fill=GREEN_FILL),
                )
                ws.conditional_formatting.add(
                    rng,
                    CellIsRule(operator="containsText", formula=['"Mismatch"'], fill=RED_FILL),
                )
                ws.conditional_formatting.add(
                    rng,
                    CellIsRule(operator="containsText", formula=['"Missing"'], fill=RED_FILL),
                )
                ws.conditional_formatting.add(
                    rng,
                    CellIsRule(operator="equal", formula=['"Multiple Issues"'], fill=AMBER_FILL),
                )

    # Auto-fit widths (sample top 200 rows for speed)
    sample_df = export_df.head(200)
    for c_idx, col_name in enumerate(cols, start=1):
        max_len = len(str(col_name))
        for val in sample_df.iloc[:, c_idx - 1]:
            s_val = "" if pd.isna(val) else str(val)
            if len(s_val) > max_len:
                max_len = len(s_val)
        ws.column_dimensions[get_column_letter(c_idx)].width = max(12, min(max_len + 4, 42))


def _build_executive_summary_sheet(
    wb: Workbook, result: ReconciliationResult, generated_at: str
) -> None:
    ws = wb.active
    ws.title = _safe_sheet_name("01_Executive_Summary")
    ws.views.sheetView[0].showGridLines = True

    ws["A1"] = "Water Meter GIS - WMS - C2M Reconciliation Report"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = f"Generated: {generated_at} | Active Systems: {', '.join(result.active_systems)}"
    ws["A2"].font = SUBTITLE_FONT
    ws["A3"] = result.spatial_note
    ws["A3"].font = SUBTITLE_FONT

    k = result.kpis
    total_unique = max(1, k["total_unique_meters"])

    rows = [
        ("Total GIS Records", k["total_gis_rows"], "-"),
        ("Total WMS Records", k["total_wms_rows"], "-"),
        ("Total C2M Records", k["total_c2m_rows"], "-"),
        ("Total Unique Meter Serial Numbers", k["total_unique_meters"], "100.0%"),
        ("Fully Matched Meters", k["fully_matched"], f"{k['match_rate_pct']:.2f}%"),
        ("Meters Requiring Review", k["requiring_review"], f"{(k['requiring_review'] / total_unique) * 100:.2f}%"),
        ("Missing in GIS (Unique Meters)", k["missing_in_gis"], f"{(k['missing_in_gis'] / total_unique) * 100:.2f}%"),
        ("Missing in WMS (Unique Meters)", k["missing_in_wms"], f"{(k['missing_in_wms'] / total_unique) * 100:.2f}%"),
        ("Missing in C2M (Unique Meters)", k["missing_in_c2m"], f"{(k['missing_in_c2m'] / total_unique) * 100:.2f}%"),
        ("Serial Mismatches (Meter Replacements)", k.get("serial_mismatches", 0), f"{(k.get('serial_mismatches', 0) / total_unique) * 100:.2f}%"),
        ("HCN Mismatches", k["hcn_mismatches"], f"{(k['hcn_mismatches'] / total_unique) * 100:.2f}%"),
        ("Parcel ID Mismatches", k["parcel_mismatches"], f"{(k['parcel_mismatches'] / total_unique) * 100:.2f}%"),
        ("DMA / DMZ Mismatches", k.get("dma_dmz_mismatches", 0), f"{(k.get('dma_dmz_mismatches', 0) / total_unique) * 100:.2f}%"),
        ("Contested Full Matches (Duplicates)", k.get("contested_full_matches", 0), f"{(k.get('contested_full_matches', 0) / total_unique) * 100:.2f}%"),
        ("Matched via Fallback / Account Chain", k.get("secondary_matched_count", 0), f"{(k.get('secondary_matched_count', 0) / total_unique) * 100:.2f}%"),
        ("High Priority Gaps (Active Meters)", k.get("high_priority_active_gaps", 0), f"{(k.get('high_priority_active_gaps', 0) / total_unique) * 100:.2f}%"),
        ("Meters with Multiple Issues", k["multiple_issues_meters"], f"{(k['multiple_issues_meters'] / total_unique) * 100:.2f}%"),
        ("Duplicate Serial Rows (Across Systems)", k["duplicate_serial_rows"], "-"),
        ("Blank / Missing Serial Rows", k["blank_serial_rows"], "-"),
        ("Spatial Discrepancy Rows", k["spatial_discrepancy_rows"], "-"),
    ]

    headers = ["Metric", "Count", "Share of Unique Meters"]
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=5, column=c_idx, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER

    for r_offset, (metric, count, pct) in enumerate(rows, start=6):
        c1 = ws.cell(row=r_offset, column=1, value=metric)
        c2 = ws.cell(row=r_offset, column=2, value=int(count))
        c3 = ws.cell(row=r_offset, column=3, value=pct)
        c1.font = BOLD_FONT if "Unique" in metric or "Matched" in metric else BODY_FONT
        c2.font = BODY_FONT
        c2.number_format = "#,##0"
        c3.font = BODY_FONT
        c3.alignment = Alignment(horizontal="right")
        for cell in (c1, c2, c3):
            cell.border = THIN_BORDER
            if r_offset % 2 == 1:
                cell.fill = ZEBRA_FILL

    # Add Status Breakdown table starting at row 23
    start_row = 23
    ws.cell(row=start_row - 1, column=1, value="Overall Reconciliation Status Breakdown").font = SECTION_FONT
    for c_idx, h in enumerate(["Overall_Status", "Unique_Meters"], start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=h)
        cell.fill = SUBHEADER_FILL
        cell.font = HEADER_FONT
        cell.border = THIN_BORDER

    sb = result.status_breakdown
    for i, (_, r) in enumerate(sb.iterrows(), start=start_row + 1):
        c1 = ws.cell(row=i, column=1, value=str(r["Overall_Status"]))
        c2 = ws.cell(row=i, column=2, value=int(r["Unique_Meters"]))
        c1.font = BODY_FONT
        c2.font = BODY_FONT
        c2.number_format = "#,##0"
        c1.border = THIN_BORDER
        c2.border = THIN_BORDER

    if not sb.empty:
        chart = BarChart()
        chart.type = "col"
        chart.style = 10
        chart.title = "Unique Meters by Overall Reconciliation Status"
        chart.y_axis.title = "Meter Count"
        data_ref = Reference(ws, min_col=2, min_row=start_row, max_row=start_row + len(sb))
        cats_ref = Reference(ws, min_col=1, min_row=start_row + 1, max_row=start_row + len(sb))
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.legend = None
        chart.width = 18
        chart.height = 11
        ws.add_chart(chart, "E5")

    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 24
    ws.freeze_panes = "A6"


def _build_pivot_sheet(
    wb: Workbook,
    result: ReconciliationResult,
    custom_pivot: Optional[pd.DataFrame],
) -> None:
    ws = wb.create_sheet(title=_safe_sheet_name("02_Pivot_Analysis"))
    ws.views.sheetView[0].showGridLines = True
    ws["A1"] = "Pre-Built & Custom Pivot Summary Tables"
    ws["A1"].font = TITLE_FONT

    presets = build_preset_pivots(result)
    if custom_pivot is not None and not custom_pivot.empty:
        presets = {"Custom_User_Pivot": custom_pivot, **presets}

    curr_row = 3
    for title, p_df in presets.items():
        if p_df.empty:
            continue
        ws.cell(row=curr_row, column=1, value=title.replace("_", " ")).font = SECTION_FONT
        curr_row += 1
        cols = list(p_df.columns)
        for c_idx, col_name in enumerate(cols, start=1):
            cell = ws.cell(row=curr_row, column=c_idx, value=str(col_name))
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.border = THIN_BORDER
        curr_row += 1
        for row_vals in p_df.itertuples(index=False, name=None):
            for c_idx, val in enumerate(row_vals, start=1):
                cell = ws.cell(row=curr_row, column=c_idx, value=val)
                cell.font = BODY_FONT
                cell.border = THIN_BORDER
            curr_row += 1
        curr_row += 2

    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = max((len(str(cell.value or "")) for cell in col[:100]), default=12)
        ws.column_dimensions[col_letter].width = max(14, min(max_len + 4, 38))


def generate_excel_report(
    result: ReconciliationResult,
    custom_pivot: Optional[pd.DataFrame] = None,
) -> bytes:
    """Build the complete multi-sheet Excel workbook and return raw bytes."""
    wb = Workbook()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Executive Summary + Chart
    _build_executive_summary_sheet(wb, result, generated_at)

    # 2. Pivot Analysis
    _build_pivot_sheet(wb, result, custom_pivot)

    # 3. Master Pivot Data (Excel ListObject Table)
    pivot_cols = [
        c
        for c in [
            "Serial_Number",
            "Match_Method",
            "Presence_Combo",
            "Overall_Status",
            "Priority_Tier",
            "Lifecycle_Status",
            "Serial_Status",
            "HCN_Status",
            "Parcel_Status",
            "DMA_Status",
            "DMZ_Status",
            "Coord_Diff_Status",
            "Zone_Group",
            "In_GIS",
            "In_WMS",
            "In_C2M",
            "Issue_Count",
        ]
        if c in result.master_df.columns
    ]
    _write_dataframe_sheet(
        wb,
        "03_Master_Pivot_Data",
        result.master_df[pivot_cols],
        as_excel_table=True,
        table_name="MasterPivotDataTbl",
    )

    # 4. Master Reconciliation
    master_export_cols = [
        c
        for c in result.master_df.columns
        if not c.endswith("_Trim_Serial")
        and not c.endswith("_Trim_HCN")
        and not c.endswith("_Trim_Parcel")
        and not c.endswith("_Trim_DMA")
        and not c.endswith("_Trim_DMZ")
        and not c.endswith("_HCN_Missing")
        and not c.endswith("_Parcel_Missing")
        and not c.endswith("_Account_Missing")
        and not c.endswith("_DMA_Missing")
        and not c.endswith("_DMZ_Missing")
    ]
    _write_dataframe_sheet(
        wb,
        "04_Master_Reconciliation",
        result.master_df[master_export_cols],
        status_highlight_cols={"Overall_Status", "Serial_Status", "HCN_Status", "Parcel_Status", "DMA_Status"},
    )

    # 5-10. Pairwise Directed Gaps
    gap_sheets = [
        ("05_GIS_Not_In_C2M", "GIS_Not_In_C2M"),
        ("06_C2M_Not_In_GIS", "C2M_Not_In_GIS"),
        ("07_GIS_Not_In_WMS", "GIS_Not_In_WMS"),
        ("08_WMS_Not_In_GIS", "WMS_Not_In_GIS"),
        ("09_WMS_Not_In_C2M", "WMS_Not_In_C2M"),
        ("10_C2M_Not_In_WMS", "C2M_Not_In_WMS"),
    ]
    compact_cols = [
        c
        for c in [
            "Serial_Number",
            "Match_Method",
            "Presence_Combo",
            "Overall_Status",
            "Priority_Tier",
            "GIS_Serial",
            "WMS_Serial",
            "C2M_Serial",
            "GIS_HCN",
            "WMS_HCN",
            "C2M_HCN",
            "Suggested_HCN_Fix",
            "GIS_Parcel",
            "WMS_Parcel",
            "C2M_Parcel",
            "Suggested_Parcel_Fix",
            "GIS_DMA",
            "WMS_DMA",
            "C2M_DMA",
            "Suggested_DMA_Fix",
            "Zone_Group",
            "X_UTM37N",
            "Y_UTM37N",
            "Issues_List",
        ]
        if c in result.master_df.columns
    ]
    for sheet_title, gap_key in gap_sheets:
        if gap_key in result.pairwise_gaps:
            gdf = result.pairwise_gaps[gap_key]
            _write_dataframe_sheet(
                wb,
                sheet_title,
                gdf[compact_cols] if not gdf.empty else gdf,
                empty_message=f"0 records found for {gap_key}.",
            )

    # 11. HCN Mismatches
    _write_dataframe_sheet(
        wb,
        "11_HCN_Mismatches",
        result.hcn_mismatches[compact_cols] if not result.hcn_mismatches.empty else result.hcn_mismatches,
        empty_message="0 genuine HCN mismatches found.",
    )

    # 12. Parcel ID Mismatches
    _write_dataframe_sheet(
        wb,
        "12_Parcel_Mismatches",
        result.parcel_mismatches[compact_cols] if not result.parcel_mismatches.empty else result.parcel_mismatches,
        empty_message="0 genuine Parcel ID mismatches found.",
    )

    # 13. Duplicates (+ Cardinality Conflicts)
    dup_combined = result.duplicates_df
    if not result.cardinality_conflicts_df.empty:
        card_renamed = result.cardinality_conflicts_df.rename(
            columns={
                "Conflict_Type": "Duplicate_Type",
                "Identifier": "Duplicate_Key",
                "Distinct_Values": "HCN",
            }
        )
        dup_combined = pd.concat([dup_combined, card_renamed], ignore_index=True)
    _write_dataframe_sheet(
        wb,
        "13_Duplicate_Records",
        dup_combined,
        empty_message="0 duplicate identifiers or cardinality conflicts found.",
    )

    # 14. Data Quality Issues (Blank Serials / Missing Attributes)
    _write_dataframe_sheet(
        wb,
        "14_Data_Quality_Issues",
        result.data_quality_df,
        empty_message="0 blank Serial Numbers or missing required attributes found.",
    )

    # 15. Spatial Discrepancies
    _write_dataframe_sheet(
        wb,
        "15_Spatial_Discrepancies",
        result.spatial_discrepancies_df,
        empty_message=result.spatial_note,
    )

    # 16. Multiple Issues
    _write_dataframe_sheet(
        wb,
        "16_Multiple_Issues",
        result.multiple_issues_df[compact_cols] if not result.multiple_issues_df.empty else result.multiple_issues_df,
        empty_message="0 meters have multiple simultaneous issues.",
    )

    # 17. Serial Mismatches (Meter Replacements matched via HCN+Parcel / Account Chain)
    _write_dataframe_sheet(
        wb,
        "17_Serial_Mismatches",
        result.serial_mismatches[compact_cols] if not result.serial_mismatches.empty else result.serial_mismatches,
        empty_message="0 secondary-matched Serial Number mismatches found.",
    )

    # 18. DMA / DMZ Mismatches
    _write_dataframe_sheet(
        wb,
        "18_DMA_DMZ_Mismatches",
        result.dma_dmz_mismatches[compact_cols] if not result.dma_dmz_mismatches.empty else result.dma_dmz_mismatches,
        empty_message="0 cross-system DMA or DMZ mismatches found.",
    )

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
