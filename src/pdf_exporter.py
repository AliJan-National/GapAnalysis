"""Executive management PDF report generator using ReportLab and Matplotlib."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.analyzer import ReconciliationResult
from src.pivot_engine import build_preset_pivots

PRIMARY_HEX = "#1B4F72"
ACCENT_HEX = "#2E86C1"
GREEN_HEX = "#1E8449"
RED_HEX = "#C0392B"
AMBER_HEX = "#D68910"


def _add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(
        1.5 * cm,
        1.1 * cm,
        "Water Meter GIS - WMS - C2M Reconciliation Report | Confidential Utility Operations",
    )
    canvas.drawRightString(A4[0] - 1.5 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(
    data: list[list[str]],
    col_widths: Optional[list[float]] = None,
    header_bg: str = PRIMARY_HEX,
) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def _render_status_chart(result: ReconciliationResult) -> io.BytesIO:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180)

    # Chart 1: System Volume vs Matched
    sys_labels = result.active_systems + ["Unique Meters", "Fully Matched"]
    sys_vals = [
        result.system_row_counts.get(s, 0) for s in result.active_systems
    ] + [
        result.kpis["total_unique_meters"],
        result.kpis["fully_matched"],
    ]
    bar_colors = [ACCENT_HEX] * len(result.active_systems) + [PRIMARY_HEX, GREEN_HEX]
    bars1 = axes[0].bar(sys_labels, sys_vals, color=bar_colors, edgecolor="none")
    axes[0].set_title("System Volume & Match Summary", fontsize=10, fontweight="bold", color=PRIMARY_HEX)
    axes[0].set_ylabel("Meter Count", fontsize=8)
    axes[0].tick_params(axis="x", labelsize=7.5, rotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars1:
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height(),
            f"{int(b.get_height()):,}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Chart 2: Top Issue Occurrences
    ib = result.issue_breakdown.head(8)
    if not ib.empty:
        ib_sorted = ib.iloc[::-1]
        bars2 = axes[1].barh(ib_sorted["Issue_Type"], ib_sorted["Occurrences"], color=RED_HEX)
        axes[1].set_title("Top Discrepancy Occurrences", fontsize=10, fontweight="bold", color=PRIMARY_HEX)
        axes[1].set_xlabel("Occurrences", fontsize=8)
        axes[1].tick_params(axis="y", labelsize=7)
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)
        for b in bars2:
            axes[1].text(
                b.get_width(),
                b.get_y() + b.get_height() / 2,
                f" {int(b.get_width()):,}",
                va="center",
                ha="left",
                fontsize=7,
            )
    else:
        axes[1].text(0.5, 0.5, "No Discrepancies Detected", ha="center", va="center", fontsize=10)
        axes[1].axis("off")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _df_to_sample_table(df: pd.DataFrame, cols: list[str], max_rows: int = 8) -> Table:
    use_cols = [c for c in cols if c in df.columns]
    sub = df[use_cols].head(max_rows)
    data = [use_cols] + [
        [str(v)[:28] for v in row] for row in sub.itertuples(index=False, name=None)
    ]
    return _styled_table(data)


def generate_pdf_report(
    result: ReconciliationResult,
    uploaded_file_names: Optional[dict[str, list[str]]] = None,
) -> bytes:
    """Generate an executive management PDF report in memory and return bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=17,
        textColor=colors.HexColor(PRIMARY_HEX),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor(PRIMARY_HEX),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    meta_style = ParagraphStyle(
        "Meta",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=8,
    )

    k = result.kpis
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_u = max(1, k["total_unique_meters"])

    story = []
    story.append(Paragraph("Water Meter GIS - WMS - C2M Reconciliation Report", title_style))
    story.append(
        Paragraph(
            f"<b>Generated:</b> {generated_at} &nbsp;|&nbsp; "
            f"<b>Active Systems:</b> {', '.join(result.active_systems)} &nbsp;|&nbsp; "
            f"<b>Integration Health:</b> {k['match_rate_pct']:.2f}% Fully Matched",
            meta_style,
        )
    )

    if uploaded_file_names:
        file_lines = [
            f"<b>{sys_n}:</b> {', '.join(files)}"
            for sys_n, files in uploaded_file_names.items()
            if files
        ]
        if file_lines:
            story.append(Paragraph("<b>Input Datasets:</b> " + " &nbsp;|&nbsp; ".join(file_lines), meta_style))

    story.append(Paragraph("1. Executive Summary & KPI Overview", h2_style))
    story.append(
        Paragraph(
            f"Out of <b>{k['total_unique_meters']:,}</b> unique water meter Serial Numbers reconciled across "
            f"<b>{', '.join(result.active_systems)}</b>, <b>{k['fully_matched']:,}</b> meters "
            f"(<b>{k['match_rate_pct']:.2f}%</b>) are fully synchronized across all attributes, while "
            f"<b>{k['requiring_review']:,}</b> meters require cross-team review and remediation.",
            body_style,
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    kpi_rows = [
        ["KPI Metric", "Exact Count", "Share / Notes"],
        ["Total GIS Records", f"{k['total_gis_rows']:,}", "Raw uploaded/loaded rows"],
        ["Total WMS Records", f"{k['total_wms_rows']:,}", "Raw uploaded/loaded rows"],
        ["Total C2M Records", f"{k['total_c2m_rows']:,}", "Raw uploaded/loaded rows"],
        ["Total Unique Meter Serials", f"{k['total_unique_meters']:,}", "100.0% (Deduplicated Join Key)"],
        ["Fully Matched Meters", f"{k['fully_matched']:,}", f"{k['match_rate_pct']:.2f}%"],
        ["Meters Requiring Review", f"{k['requiring_review']:,}", f"{(k['requiring_review']/total_u)*100:.2f}%"],
        ["Missing in GIS", f"{k['missing_in_gis']:,}", f"{(k['missing_in_gis']/total_u)*100:.2f}%"],
        ["Missing in WMS", f"{k['missing_in_wms']:,}", f"{(k['missing_in_wms']/total_u)*100:.2f}%"],
        ["Missing in C2M", f"{k['missing_in_c2m']:,}", f"{(k['missing_in_c2m']/total_u)*100:.2f}%"],
        ["Serial Mismatches (Replacements)", f"{k.get('serial_mismatches', 0):,}", "Matched via HCN+Parcel / Account"],
        ["HCN Mismatches", f"{k['hcn_mismatches']:,}", f"{(k['hcn_mismatches']/total_u)*100:.2f}%"],
        ["Parcel ID Mismatches", f"{k['parcel_mismatches']:,}", f"{(k['parcel_mismatches']/total_u)*100:.2f}%"],
        ["DMA / DMZ Mismatches", f"{k.get('dma_dmz_mismatches', 0):,}", "Network zone disagreement"],
        ["High Priority Active Gaps", f"{k.get('high_priority_active_gaps', 0):,}", "Active lifecycle meters with gaps"],
        ["Duplicate Serial Rows", f"{k['duplicate_serial_rows']:,}", "Conflicting source rows"],
        ["Blank / Missing Serial Rows", f"{k['blank_serial_rows']:,}", "Isolated in Data Quality"],
        ["Spatial Discrepancy Rows", f"{k['spatial_discrepancy_rows']:,}", "Geometry / bounds / distance"],
    ]
    story.append(_styled_table(kpi_rows, col_widths=[7.5 * cm, 3.5 * cm, 6.5 * cm]))
    story.append(Spacer(1, 0.35 * cm))

    # Charts
    chart_buf = _render_status_chart(result)
    story.append(Image(chart_buf, width=17.5 * cm, height=6.7 * cm))

    story.append(PageBreak())
    story.append(Paragraph("2. Missing Meter & Presence Gap Analysis", h2_style))
    pres_rows = [["Presence Combination", "Unique Meters", "Share"]]
    for _, r in result.presence_breakdown.iterrows():
        cnt = int(r["Unique_Meters"])
        pres_rows.append([str(r["Presence_Combination"]), f"{cnt:,}", f"{(cnt/total_u)*100:.2f}%"])
    story.append(_styled_table(pres_rows, col_widths=[8.5 * cm, 4.5 * cm, 4.5 * cm]))

    if result.pairwise_gaps:
        story.append(Spacer(1, 0.3 * cm))
        pair_rows = [["Directed Gap Direction", "Missing Meter Count"]]
        for g_key, g_df in result.pairwise_gaps.items():
            pair_rows.append([g_key.replace("_", " "), f"{len(g_df):,}"])
        story.append(_styled_table(pair_rows, col_widths=[11.0 * cm, 6.5 * cm], header_bg=ACCENT_HEX))

    story.append(Paragraph("3. Attribute & Identity Mismatches (Serial, HCN, Parcel, DMA)", h2_style))
    story.append(
        Paragraph(
            f"Detected <b>{k.get('serial_mismatches', 0):,}</b> secondary-matched Serial mismatches (meter replacement candidates), "
            f"<b>{k['hcn_mismatches']:,}</b> genuine HCN mismatches, <b>{k['parcel_mismatches']:,}</b> genuine Parcel ID mismatches, and "
            f"<b>{k.get('dma_dmz_mismatches', 0):,}</b> DMA/DMZ mismatches.",
            body_style,
        )
    )
    if not result.serial_mismatches.empty:
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph("<b>Sample Serial Mismatches / Meter Replacements (Top 6):</b>", body_style))
        story.append(
            _df_to_sample_table(
                result.serial_mismatches,
                ["GIS_Serial", "WMS_Serial", "C2M_Serial", "GIS_HCN", "Match_Method"],
                max_rows=6,
            )
        )
    if not result.hcn_mismatches.empty:
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph("<b>Sample HCN Mismatches (Top 6):</b>", body_style))
        story.append(
            _df_to_sample_table(
                result.hcn_mismatches,
                ["Serial_Number", "GIS_HCN", "WMS_HCN", "C2M_HCN", "HCN_Status"],
                max_rows=6,
            )
        )
    if not result.parcel_mismatches.empty:
        story.append(Spacer(1, 0.2 * cm))
        story.append(Paragraph("<b>Sample Parcel ID Mismatches (Top 6):</b>", body_style))
        story.append(
            _df_to_sample_table(
                result.parcel_mismatches,
                ["Serial_Number", "GIS_Parcel", "WMS_Parcel", "C2M_Parcel", "Parcel_Status"],
                max_rows=6,
            )
        )

    story.append(Paragraph("4. Duplicates & Spatial Integrity Summary", h2_style))
    story.append(
        Paragraph(
            f"<b>Duplicate Identifiers:</b> {len(result.duplicates_df):,} duplicate source row(s) and "
            f"{len(result.cardinality_conflicts_df):,} 1-to-many cardinality conflict(s).<br/>"
            f"<b>Spatial Validation:</b> {result.spatial_note} "
            f"Total spatial discrepancy rows flagged: <b>{k['spatial_discrepancy_rows']:,}</b>.",
            body_style,
        )
    )

    presets = build_preset_pivots(result)
    if "Status_by_Presence" in presets and not presets["Status_by_Presence"].empty:
        story.append(Paragraph("5. Pivot Summary (Overall Status vs Presence)", h2_style))
        piv = presets["Status_by_Presence"]
        piv_cols = list(piv.columns)[:7]
        piv_data = [piv_cols] + [
            [str(v)[:20] for v in row[:7]]
            for row in piv.head(12).itertuples(index=False, name=None)
        ]
        story.append(_styled_table(piv_data))

    story.append(Paragraph("6. Key Findings & Recommended Corrective Actions", h2_style))
    actions = [
        "1. <b>Resolve Missing Serials Across Systems:</b> Coordinate GIS field verification and C2M/WMS synchronization for meters present in only one or two systems.",
        "2. <b>Reconcile HCN & Parcel Conflicts:</b> Audit meters with genuine HCN or Parcel ID conflicts using customer billing records and municipal parcel layers.",
        "3. <b>Deduplicate & Enforce Data Standards:</b> Remove duplicate Serial Numbers in source databases and enforce standardized leading-zero/uppercase formatting rules.",
        "4. <b>Correct Spatial Anomalies:</b> Re-survey meters flagged with (0,0), missing geometry, out-of-Madinah coordinates, or coincident locations.",
    ]
    for act in actions:
        story.append(Paragraph(act, body_style))
        story.append(Spacer(1, 0.12 * cm))

    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    buf.seek(0)
    return buf.getvalue()
