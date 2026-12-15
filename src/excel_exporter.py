"""Multi-sheet, professionally styled Excel report generator using streaming OpenPyXL."""

from __future__ import annotations

import io
import math
import re
from datetime import datetime
from typing import Any, Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableColumn, TableStyleInfo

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
ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _safe_sheet_name(name: str) -> str:
    invalid = set('[]:*?/\\')
    cleaned = "".join("_" if ch in invalid else ch for ch in name)
    return cleaned[:31]


def _clean_excel_value(val: Any, force_str: bool = False) -> Any:
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return ""
        if force_str:
            return str(val)
        return val
    if pd.isna(val):
        return ""
    if force_str or isinstance(val, str):
        s = ILLEGAL_XML_CHARS_RE.sub("", str(val))
        return s[:32767]
    return val


def _styled_wo_cell(
    ws: Any,
    value: Any,
    font: Optional[Font] = None,
    fill: Optional[PatternFill] = None,
    border: Optional[Border] = None,
    alignment: Optional[Alignment] = None,
    number_format: Optional[str] = None,
) -> WriteOnlyCell:
    cell = WriteOnlyCell(ws, value=_clean_excel_value(value))
    if font:
        cell.font = font
    if fill:
        cell.fill = fill
    if border:
        cell.border = border
    if alignment:
        cell.alignment = alignment
    if number_format:
        cell.number_format = number_format
    return cell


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
        ws.column_dimensions["A"].width = 48
        ws.append([_styled_wo_cell(ws, sheet_name, font=TITLE_FONT)])
        ws.append([])
        ws.append([_styled_wo_cell(ws, empty_message, font=SUBTITLE_FONT)])
        return

    export_df = df.iloc[:MAX_EXCEL_ROWS].copy()
    cols = [str(c) for c in export_df.columns]

    # Set column widths & freeze panes BEFORE appending rows in write_only mode
    sample_df = export_df.head(200)
    for c_idx, col_name in enumerate(cols, start=1):
        max_len = len(col_name)
        for val in sample_df.iloc[:, c_idx - 1]:
            s_val = "" if pd.isna(val) else str(val)
            if len(s_val) > max_len:
                max_len = len(s_val)
        ws.column_dimensions[get_column_letter(c_idx)].width = max(12, min(max_len + 4, 42))

    ws.freeze_panes = "A2"

    # Header row
    header_cells = [
        _styled_wo_cell(
            ws,
            col_name,
            font=HEADER_FONT,
            fill=HEADER_FILL,
            border=THIN_BORDER,
            alignment=Alignment(horizontal="center", vertical="center", wrap_text=True),
        )
        for col_name in cols
    ]
    ws.append(header_cells)
    ws.row_dimensions[1].height = 24

    # Body rows
    id_keywords = ("serial", "hcn", "parcel", "identifier", "key", "account")
    is_id_col = [any(k in c.lower() for k in id_keywords) for c in cols]
    lightweight_mode = len(export_df) > 20_000

    for r_idx, row_vals in enumerate(export_df.itertuples(index=False, name=None), start=2):
        if lightweight_mode:
            ws.append(
                [
                    _clean_excel_value(val, force_str=is_id_col[c_idx])
                    for c_idx, val in enumerate(row_vals)
                ]
            )
        else:
            zebra_fill = ZEBRA_FILL if (r_idx % 2 == 1) else None
            row_cells = []
            for c_idx, val in enumerate(row_vals):
                c = WriteOnlyCell(
                    ws, value=_clean_excel_value(val, force_str=is_id_col[c_idx])
                )
                c.font = BODY_FONT
                c.border = THIN_BORDER
                if is_id_col[c_idx]:
                    c.number_format = "@"
                if zebra_fill:
                    c.fill = zebra_fill
                row_cells.append(c)
            ws.append(row_cells)

    last_row = len(export_df) + 1
    last_col_letter = get_column_letter(len(cols))

    if as_excel_table:
        tab = Table(displayName=table_name, ref=f"A1:{last_col_letter}{last_row}")
        tab.tableColumns = [
            TableColumn(id=idx_c, name=col_name)
            for idx_c, col_name in enumerate(cols, start=1)
        ]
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

    # Valid OOXML Conditional Formatting (CellIsRule for exact match, FormulaRule for substring)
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
                    FormulaRule(
                        formula=[f'ISNUMBER(SEARCH("Mismatch",{col_letter}2))'],
                        fill=RED_FILL,
                    ),
                )
                ws.conditional_formatting.add(
                    rng,
                    FormulaRule(
                        formula=[f'ISNUMBER(SEARCH("Missing",{col_letter}2))'],
                        fill=RED_FILL,
                    ),
                )
                ws.conditional_formatting.add(
                    rng,
                    CellIsRule(operator="equal", formula=['"Multiple Issues"'], fill=AMBER_FILL),
                )


def _build_executive_summary_sheet(
    wb: Workbook, result: ReconciliationResult, generated_at: str
) -> None:
    ws = wb.create_sheet(title=_safe_sheet_name("01_Executive_Summary"))
    ws.views.sheetView[0].showGridLines = True
    ws.column_dimensions["A"].width = 42
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 24
    ws.freeze_panes = "A6"

    ws.append([_styled_wo_cell(ws, "Water Meter GIS - WMS - C2M Reconciliation Report", font=TITLE_FONT)])
    ws.append([_styled_wo_cell(ws, f"Generated: {generated_at} | Active Systems: {', '.join(result.active_systems)}", font=SUBTITLE_FONT)])
    ws.append([_styled_wo_cell(ws, result.spatial_note, font=SUBTITLE_FONT)])
    ws.append([])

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

    # Row 5: Header
    ws.append(
        [
            _styled_wo_cell(ws, h, font=HEADER_FONT, fill=HEADER_FILL, border=THIN_BORDER, alignment=Alignment(horizontal="center", vertical="center"))
            for h in ["Metric", "Count", "Share of Unique Meters"]
        ]
    )

    for idx_r, (metric, count, pct) in enumerate(rows, start=6):
        z_fill = ZEBRA_FILL if (idx_r % 2 == 1) else None
        f_col1 = BOLD_FONT if ("Unique" in metric or "Matched" in metric) else BODY_FONT
        ws.append(
            [
                _styled_wo_cell(ws, metric, font=f_col1, fill=z_fill, border=THIN_BORDER),
                _styled_wo_cell(ws, int(count), font=BODY_FONT, fill=z_fill, border=THIN_BORDER, number_format="#,##0"),
                _styled_wo_cell(ws, pct, font=BODY_FONT, fill=z_fill, border=THIN_BORDER, alignment=Alignment(horizontal="right")),
            ]
        )

    # Blank row + Section header + Status table
    ws.append([])
    ws.append([_styled_wo_cell(ws, "Overall Reconciliation Status Breakdown", font=SECTION_FONT)])
    status_header_row = 6 + len(rows) + 2  # row 28
    ws.append(
        [
            _styled_wo_cell(ws, h, font=HEADER_FONT, fill=SUBHEADER_FILL, border=THIN_BORDER)
            for h in ["Overall_Status", "Unique_Meters"]
        ]
    )

    sb = result.status_breakdown
    for _, r in sb.iterrows():
        ws.append(
            [
                _styled_wo_cell(ws, str(r["Overall_Status"]), font=BODY_FONT, border=THIN_BORDER),
                _styled_wo_cell(ws, int(r["Unique_Meters"]), font=BODY_FONT, border=THIN_BORDER, number_format="#,##0"),
            ]
        )

    if not sb.empty:
        chart = BarChart()
        chart.type = "col"
        chart.style = 10
        chart.title = "Unique Meters by Overall Reconciliation Status"
        chart.y_axis.title = "Meter Count"
        data_ref = Reference(ws, min_col=2, min_row=status_header_row, max_row=status_header_row + len(sb))
        cats_ref = Reference(ws, min_col=1, min_row=status_header_row + 1, max_row=status_header_row + len(sb))
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.legend = None
        chart.width = 18
        chart.height = 11
        ws.add_chart(chart, "E5")


def _build_pivot_sheet(
    wb: Workbook,
    result: ReconciliationResult,
    custom_pivot: Optional[pd.DataFrame],
) -> None:
    ws = wb.create_sheet(title=_safe_sheet_name("02_Pivot_Analysis"))
    ws.views.sheetView[0].showGridLines = True

    presets = build_preset_pivots(result)
    if custom_pivot is not None and not custom_pivot.empty:
        presets = {"Custom_User_Pivot": custom_pivot, **presets}

    max_cols = max((len(p.columns) for p in presets.values() if not p.empty), default=4)
    for c_idx in range(1, max_cols + 1):
        ws.column_dimensions[get_column_letter(c_idx)].width = 24 if c_idx == 1 else 18

    ws.append([_styled_wo_cell(ws, "Pre-Built & Custom Pivot Summary Tables", font=TITLE_FONT)])
    ws.append([])

    for title, p_df in presets.items():
        if p_df.empty:
            continue
        ws.append([_styled_wo_cell(ws, title.replace("_", " "), font=SECTION_FONT)])
        ws.append(
            [
                _styled_wo_cell(ws, str(col_name), font=HEADER_FONT, fill=HEADER_FILL, border=THIN_BORDER)
                for col_name in p_df.columns
            ]
        )
        for row_vals in p_df.itertuples(index=False, name=None):
            ws.append(
                [
                    _styled_wo_cell(ws, val, font=BODY_FONT, border=THIN_BORDER)
                    for val in row_vals
                ]
            )
        ws.append([])
        ws.append([])


def generate_excel_report(
    result: ReconciliationResult,
    custom_pivot: Optional[pd.DataFrame] = None,
) -> bytes:
    """Build the complete multi-sheet Excel workbook via streaming write_only mode."""
    wb = Workbook(write_only=True)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    _build_executive_summary_sheet(wb, result, generated_at)
    _build_pivot_sheet(wb, result, custom_pivot)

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

    _write_dataframe_sheet(
        wb,
        "11_HCN_Mismatches",
        result.hcn_mismatches[compact_cols] if not result.hcn_mismatches.empty else result.hcn_mismatches,
        empty_message="0 genuine HCN mismatches found.",
    )
    _write_dataframe_sheet(
        wb,
        "12_Parcel_Mismatches",
        result.parcel_mismatches[compact_cols] if not result.parcel_mismatches.empty else result.parcel_mismatches,
        empty_message="0 genuine Parcel ID mismatches found.",
    )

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
    _write_dataframe_sheet(
        wb,
        "14_Data_Quality_Issues",
        result.data_quality_df,
        empty_message="0 blank Serial Numbers or missing required attributes found.",
    )
    _write_dataframe_sheet(
        wb,
        "15_Spatial_Discrepancies",
        result.spatial_discrepancies_df,
        empty_message=result.spatial_note,
    )
    _write_dataframe_sheet(
        wb,
        "16_Multiple_Issues",
        result.multiple_issues_df[compact_cols] if not result.multiple_issues_df.empty else result.multiple_issues_df,
        empty_message="0 meters have multiple simultaneous issues.",
    )
    _write_dataframe_sheet(
        wb,
        "17_Serial_Mismatches",
        result.serial_mismatches[compact_cols] if not result.serial_mismatches.empty else result.serial_mismatches,
        empty_message="0 secondary-matched Serial Number mismatches found.",
    )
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
