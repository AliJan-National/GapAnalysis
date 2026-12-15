"""Interactive Streamlit dashboard, Plotly visualizations, Gap Explorer, and Madinah PyDeck Map."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pydeck as pdk
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from src.analyzer import ReconciliationResult
from src.pivot_engine import (
    PIVOT_AGGFUNCS,
    PIVOT_DIMENSIONS,
    PIVOT_VALUE_FIELDS,
    build_pivot_table,
    build_preset_pivots,
)

STATUS_COLORS = {
    "Fully Matched": "#1E8449",
    "Contested Full Match (Duplicate in Source)": "#117A65",
    "Missing in C2M": "#C0392B",
    "Missing in WMS": "#E74C3C",
    "Missing in GIS": "#922B21",
    "Missing in Multiple Systems": "#7B241C",
    "Serial Mismatch Only (Meter Replacement)": "#D35400",
    "HCN Mismatch": "#D68910",
    "Parcel ID Mismatch": "#E67E22",
    "HCN and Parcel ID Mismatch": "#B9770E",
    "DMA / DMZ Mismatch": "#2874A6",
    "Coordinate Discrepancy": "#8E44AD",
    "Duplicate Serial Number": "#2E86C1",
    "Missing Attribute": "#7F8C8D",
    "Formatting Difference Only": "#3498DB",
    "Multiple Issues": "#A93226",
    "Requires Review": "#64748B",
}


def _status_rgb(status: str) -> list[int]:
    if status == "Fully Matched":
        return [30, 132, 73, 200]
    if "Missing" in status:
        return [192, 57, 43, 210]
    if "Mismatch" in status or status == "Multiple Issues":
        return [214, 137, 16, 210]
    if "Coordinate" in status:
        return [142, 68, 173, 210]
    return [46, 134, 193, 200]


def render_filter_bar(result: ReconciliationResult) -> pd.DataFrame:
    """Render global dashboard filters and return the filtered master DataFrame."""
    df = result.master_df
    with st.expander("🔍 Global Dashboard Filters & Search", expanded=False):
        c1, c2, c3, c4 = st.columns([1.4, 1.3, 1.3, 1.5])
        with c1:
            all_statuses = sorted(df["Overall_Status"].unique().tolist())
            sel_statuses = st.multiselect(
                "Reconciliation Status",
                options=all_statuses,
                default=[],
                placeholder="All statuses",
                key="flt_statuses",
            )
        with c2:
            all_pres = sorted(df["Presence_Combo"].unique().tolist())
            sel_pres = st.multiselect(
                "System Presence",
                options=all_pres,
                default=[],
                placeholder="All combinations",
                key="flt_presence",
            )
        with c3:
            all_issues = (
                result.issue_breakdown["Issue_Type"].tolist()
                if not result.issue_breakdown.empty
                else []
            )
            sel_issue = st.selectbox(
                "Issue Type Contains",
                options=["All"] + all_issues,
                index=0,
                key="flt_issue",
            )
        with c4:
            search_q = st.text_input(
                "Search Serial / HCN / Parcel",
                value="",
                placeholder="e.g. WM-100025 or 200025",
                key="flt_search",
            ).strip()

        c5, c6, c7 = st.columns([1.4, 1.4, 2.2])
        with c5:
            zones = sorted(df["Zone_Group"].unique().tolist())
            sel_zones = st.multiselect(
                "Zone / District",
                options=zones,
                default=[],
                placeholder="All zones",
                key="flt_zones",
            )
        with c6:
            methods = sorted(df["Match_Method"].unique().tolist()) if "Match_Method" in df.columns else []
            sel_methods = st.multiselect(
                "Match Method",
                options=methods,
                default=[],
                placeholder="All match methods",
                key="flt_methods",
            )
        with c7:
            priorities = sorted(df["Priority_Tier"].unique().tolist()) if "Priority_Tier" in df.columns else []
            sel_priorities = st.multiselect(
                "Priority Tier (Lifecycle)",
                options=priorities,
                default=[],
                placeholder="All priorities",
                key="flt_priorities",
            )

    mask = pd.Series(True, index=df.index)
    if sel_statuses:
        mask &= df["Overall_Status"].isin(sel_statuses)
    if sel_pres:
        mask &= df["Presence_Combo"].isin(sel_pres)
    if sel_zones:
        mask &= df["Zone_Group"].isin(sel_zones)
    if sel_methods and "Match_Method" in df.columns:
        mask &= df["Match_Method"].isin(sel_methods)
    if sel_priorities and "Priority_Tier" in df.columns:
        mask &= df["Priority_Tier"].isin(sel_priorities)
    if sel_issue != "All":
        mask &= df["Issues_List"].str.contains(sel_issue, regex=False, na=False)
    if search_q:
        q_low = search_q.lower()
        search_cols = [
            c
            for c in [
                "Serial_Number",
                "Norm_Serial",
                "GIS_HCN",
                "WMS_HCN",
                "C2M_HCN",
                "GIS_Parcel",
                "WMS_Parcel",
                "C2M_Parcel",
            ]
            if c in df.columns
        ]
        s_mask = pd.Series(False, index=df.index)
        for sc in search_cols:
            s_mask |= df[sc].astype(str).str.lower().str.contains(q_low, regex=False, na=False)
        mask &= s_mask

    filtered = df.loc[mask]
    if len(filtered) != len(df):
        st.info(
            f"Active Filters Applied: Showing **{len(filtered):,}** of **{len(df):,}** unique water meters."
        )
    return filtered


def _kpi_card(col, label: str, value: str, sub: str = "", color: str = "#1B4F72") -> None:
    col.markdown(
        f"""
        <div style="background:#FFFFFF;border-left:4px solid {color};border-radius:8px;
                    padding:12px 14px;box-shadow:0 1px 3px rgba(0,0,0,0.08);margin-bottom:8px;">
            <div style="font-size:0.78rem;color:#64748B;font-weight:600;text-transform:uppercase;">{label}</div>
            <div style="font-size:1.5rem;font-weight:700;color:#0F172A;margin-top:2px;">{value}</div>
            <div style="font-size:0.75rem;color:#475569;margin-top:2px;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_executive_overview(
    result: ReconciliationResult, filtered_df: pd.DataFrame
) -> None:
    """Render KPI cards and interactive Plotly charts."""
    k = result.kpis
    is_filtered = len(filtered_df) != len(result.master_df)

    # Top KPIs (always reflect exact global totals when unfiltered, or dynamic slice when filtered)
    active_total = len(filtered_df)
    active_matched = int((filtered_df["Overall_Status"] == "Fully Matched").sum())
    active_rate = (active_matched / active_total * 100.0) if active_total > 0 else 0.0
    active_review = active_total - active_matched

    r1 = st.columns(6)
    _kpi_card(r1[0], "GIS Records", f"{k['total_gis_rows']:,}", "Raw uploaded rows", "#2E86C1")
    _kpi_card(r1[1], "WMS Records", f"{k['total_wms_rows']:,}", "Raw uploaded rows", "#2E86C1")
    _kpi_card(r1[2], "C2M Records", f"{k['total_c2m_rows']:,}", "Raw uploaded rows", "#2E86C1")
    _kpi_card(
        r1[3],
        "Unique Meters" + (" (Filtered)" if is_filtered else ""),
        f"{active_total:,}",
        f"Global total: {k['total_unique_meters']:,}",
        "#1B4F72",
    )
    _kpi_card(
        r1[4],
        "Fully Matched",
        f"{active_matched:,}",
        f"{active_rate:.1f}% match rate",
        "#1E8449",
    )
    _kpi_card(
        r1[5],
        "Requires Review",
        f"{active_review:,}",
        f"{(100.0 - active_rate):.1f}% with gaps",
        "#C0392B",
    )

    r2 = st.columns(6)
    miss_gis = int((~filtered_df["In_GIS"]).sum()) if "GIS" in result.active_systems else 0
    miss_wms = int((~filtered_df["In_WMS"]).sum()) if "WMS" in result.active_systems else 0
    miss_c2m = int((~filtered_df["In_C2M"]).sum()) if "C2M" in result.active_systems else 0
    ser_mm = int(filtered_df["Serial_Status"].str.contains("Mismatch", na=False).sum()) if "Serial_Status" in filtered_df.columns else 0
    hcn_mm = int(filtered_df["HCN_Status"].str.contains("Mismatch", na=False).sum())
    parcel_mm = int(filtered_df["Parcel_Status"].str.contains("Mismatch", na=False).sum())
    dma_mm = int((filtered_df["DMA_Status"].str.contains("Mismatch", na=False) | filtered_df["DMZ_Status"].str.contains("Mismatch", na=False)).sum()) if "DMA_Status" in filtered_df.columns else 0

    _kpi_card(r2[0], "Missing in GIS", f"{miss_gis:,}", "Absent from GIS", "#C0392B")
    _kpi_card(r2[1], "Missing in WMS", f"{miss_wms:,}", "Absent from WMS", "#C0392B")
    _kpi_card(r2[2], "Missing in C2M", f"{miss_c2m:,}", "Absent from C2M", "#C0392B")
    _kpi_card(r2[3], "Serial Mismatches", f"{ser_mm:,}", "Meter replacements (HCN+Parcel)", "#D35400")
    _kpi_card(r2[4], "HCN / Parcel Mismatches", f"{hcn_mm:,} / {parcel_mm:,}", f"DMA/DMZ mismatches: {dma_mm:,}", "#D68910")
    _kpi_card(
        r2[5],
        "Duplicate / Active Gaps",
        f"{k['duplicate_serial_rows']:,}",
        f"Active priority gaps: {k.get('high_priority_active_gaps', 0):,}",
        "#64748B",
    )

    st.markdown("---")
    if not HAS_PLOTLY:
        st.warning("Plotly is not installed; displaying built-in Streamlit charts.")
        st.bar_chart(filtered_df["Overall_Status"].value_counts())
        return

    c_left, c_right = st.columns(2)

    with c_left:
        status_counts = (
            filtered_df["Overall_Status"]
            .value_counts()
            .rename_axis("Overall_Status")
            .reset_index(name="Count")
        )
        fig1 = px.bar(
            status_counts,
            x="Count",
            y="Overall_Status",
            orientation="h",
            color="Overall_Status",
            color_discrete_map=STATUS_COLORS,
            text="Count",
            title="Overall Reconciliation Status Distribution",
        )
        fig1.update_layout(showlegend=False, height=380, margin=dict(l=10, r=20, t=40, b=10))
        fig1.update_traces(textposition="outside")
        st.plotly_chart(fig1, use_container_width=True)

    with c_right:
        pres_counts = (
            filtered_df["Presence_Combo"]
            .value_counts()
            .rename_axis("Presence")
            .reset_index(name="Count")
        )
        fig2 = px.pie(
            pres_counts,
            names="Presence",
            values="Count",
            hole=0.45,
            title="Cross-System Presence Breakdown (Venn Segments)",
        )
        fig2.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        sys_names = result.active_systems
        sys_totals = [result.system_row_counts.get(s, 0) for s in sys_names]
        matched_in_sys = [
            int((filtered_df[f"In_{s}"] & (filtered_df["Overall_Status"] == "Fully Matched")).sum())
            for s in sys_names
        ]
        fig3 = go.Figure(
            data=[
                go.Bar(name="Total Raw Records", x=sys_names, y=sys_totals, marker_color="#2E86C1"),
                go.Bar(name="Fully Matched Unique", x=sys_names, y=matched_in_sys, marker_color="#1E8449"),
            ]
        )
        fig3.update_layout(
            barmode="group",
            title="System-Wise Record Volume vs. Fully Matched",
            height=360,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        exploded = (
            filtered_df.loc[filtered_df["Issues_List"] != "None", "Issues_List"]
            .str.split("; ")
            .explode()
        )
        if not exploded.empty:
            iss_df = (
                exploded.value_counts()
                .head(10)
                .rename_axis("Issue_Type")
                .reset_index(name="Occurrences")
                .iloc[::-1]
            )
            fig4 = px.bar(
                iss_df,
                x="Occurrences",
                y="Issue_Type",
                orientation="h",
                text="Occurrences",
                title="Top 10 Discrepancy Occurrences (Issue-Level)",
                color_discrete_sequence=["#C0392B"],
            )
            fig4.update_layout(height=360, margin=dict(l=10, r=20, t=40, b=10))
            fig4.update_traces(textposition="outside")
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.success("Zero discrepancy occurrences in the current selection!")

    # HCN vs Parcel Mismatch Breakdown & Pairwise Gaps
    c5, c6 = st.columns(2)
    with c5:
        attr_rows = []
        for attr_name, col in [("HCN", "HCN_Status"), ("Parcel ID", "Parcel_Status")]:
            vc = filtered_df[col].value_counts()
            for k_val, v_cnt in vc.items():
                attr_rows.append({"Attribute": attr_name, "Status": k_val, "Meters": int(v_cnt)})
        attr_df = pd.DataFrame(attr_rows)
        fig5 = px.bar(
            attr_df,
            x="Attribute",
            y="Meters",
            color="Status",
            barmode="stack",
            title="HCN & Parcel ID Comparison Breakdown",
        )
        fig5.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig5, use_container_width=True)

    with c6:
        pair_rows = []
        for label, p_sys, a_sys in [
            ("GIS -> C2M", "GIS", "C2M"),
            ("C2M -> GIS", "C2M", "GIS"),
            ("GIS -> WMS", "GIS", "WMS"),
            ("WMS -> GIS", "WMS", "GIS"),
            ("WMS -> C2M", "WMS", "C2M"),
            ("C2M -> WMS", "C2M", "WMS"),
        ]:
            if p_sys in result.active_systems and a_sys in result.active_systems:
                cnt = int((filtered_df[f"In_{p_sys}"] & ~filtered_df[f"In_{a_sys}"]).sum())
                pair_rows.append({"Direction": label, "Missing_Count": cnt})
        if pair_rows:
            pair_df = pd.DataFrame(pair_rows)
            fig6 = px.bar(
                pair_df,
                x="Direction",
                y="Missing_Count",
                text="Missing_Count",
                title="Directed Missing Record Analysis (Present -> Absent)",
                color_discrete_sequence=["#D68910"],
            )
            fig6.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
            fig6.update_traces(textposition="outside")
            st.plotly_chart(fig6, use_container_width=True)


def render_gap_explorer(
    result: ReconciliationResult, filtered_df: pd.DataFrame
) -> None:
    """Render searchable, filterable meter-level gap tables and single-meter inspector."""
    categories = ["Master Reconciliation (Filtered)"]
    gap_map: dict[str, pd.DataFrame] = {}

    for key, label in [
        ("GIS_Not_In_C2M", "GIS -> C2M (In GIS, Missing in C2M)"),
        ("C2M_Not_In_GIS", "C2M -> GIS (In C2M, Missing in GIS)"),
        ("GIS_Not_In_WMS", "GIS -> WMS (In GIS, Missing in WMS)"),
        ("WMS_Not_In_GIS", "WMS -> GIS (In WMS, Missing in GIS)"),
        ("WMS_Not_In_C2M", "WMS -> C2M (In WMS, Missing in C2M)"),
        ("C2M_Not_In_WMS", "C2M -> WMS (In C2M, Missing in WMS)"),
    ]:
        if key in result.pairwise_gaps:
            categories.append(label)
            gap_map[label] = result.pairwise_gaps[key]

    extra_views = [
        ("Serial Mismatches (Meter Replacements)", result.serial_mismatches),
        ("HCN Mismatches", result.hcn_mismatches),
        ("Parcel ID Mismatches", result.parcel_mismatches),
        ("DMA / DMZ Mismatches", result.dma_dmz_mismatches),
        ("Multiple Issues", result.multiple_issues_df),
        ("Duplicate Records (Source Rows)", result.duplicates_df),
        ("1-to-Many Cardinality Conflicts", result.cardinality_conflicts_df),
        ("Data Quality Issues (Blank IDs)", result.data_quality_df),
    ]
    for label, v_df in extra_views:
        categories.append(label)
        gap_map[label] = v_df

    sel_cat = st.selectbox("Select Gap / Audit View", options=categories, index=0)

    if sel_cat == "Master Reconciliation (Filtered)":
        view_df = filtered_df
    else:
        view_df = gap_map[sel_cat]

    display_cols = [
        c
        for c in [
            "Serial_Number",
            "Match_Method",
            "Priority_Tier",
            "In_GIS",
            "In_WMS",
            "In_C2M",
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
            "Overall_Status",
            "Issues_List",
        ]
        if c in view_df.columns
    ]
    if not display_cols:
        display_cols = list(view_df.columns)

    c_info, c_dl = st.columns([3, 1])
    c_info.markdown(f"**{sel_cat}** — **{len(view_df):,}** record(s)")
    if not view_df.empty:
        safe_fn = f"{sel_cat.lower().replace(' ', '_').replace('->', 'to')}.csv"
        if len(view_df) <= 5000:
            c_dl.download_button(
                label="⬇ Download View (CSV)",
                data=view_df[display_cols].to_csv(index=False).encode("utf-8-sig"),
                file_name=safe_fn,
                mime="text/csv",
                use_container_width=True,
            )
        else:
            if c_dl.button("Prepare View CSV", key=f"prep_csv_{sel_cat}", use_container_width=True):
                st.session_state["gap_view_csv"] = (
                    sel_cat,
                    view_df[display_cols].to_csv(index=False).encode("utf-8-sig"),
                )
            cached_csv = st.session_state.get("gap_view_csv")
            if cached_csv and cached_csv[0] == sel_cat:
                c_dl.download_button(
                    label="⬇ Download View (CSV)",
                    data=cached_csv[1],
                    file_name=safe_fn,
                    mime="text/csv",
                    use_container_width=True,
                )

    if view_df.empty:
        st.success(f"0 records found in '{sel_cat}'.")
    else:
        max_display = 1000
        if len(view_df) > max_display:
            st.caption(
                f"Displaying first {max_display:,} of {len(view_df):,} rows for smooth UI responsiveness. Use Global Filters or Download CSV for full dataset."
            )
        show_df = view_df[display_cols].head(max_display)

        def _highlight_conflicts(row: pd.Series) -> list[str]:
            styles = [""] * len(row)
            col_idx = {c: i for i, c in enumerate(row.index)}
            overall_str = str(row.get("Overall_Status", ""))
            if "Serial Mismatch" in overall_str:
                for sc in ("GIS_Serial", "WMS_Serial", "C2M_Serial"):
                    if sc in col_idx:
                        styles[col_idx[sc]] = "background-color: #FDEBD0; color: #7E5109;"
            if row.get("Suggested_HCN_Fix", ""):
                for hc in ("GIS_HCN", "WMS_HCN", "C2M_HCN", "Suggested_HCN_Fix"):
                    if hc in col_idx:
                        styles[col_idx[hc]] = "background-color: #FADBD8; color: #78281F;"
            if row.get("Suggested_Parcel_Fix", ""):
                for pc in ("GIS_Parcel", "WMS_Parcel", "C2M_Parcel", "Suggested_Parcel_Fix"):
                    if pc in col_idx:
                        styles[col_idx[pc]] = "background-color: #FCF3CF; color: #7D6608;"
            if row.get("Suggested_DMA_Fix", ""):
                for dc in ("GIS_DMA", "WMS_DMA", "C2M_DMA", "Suggested_DMA_Fix"):
                    if dc in col_idx:
                        styles[col_idx[dc]] = "background-color: #D6EAF8; color: #1B4F72;"
            return styles

        try:
            styled = show_df.style.apply(_highlight_conflicts, axis=1)
            st.dataframe(styled, use_container_width=True, height=420)
        except Exception:
            st.dataframe(show_df, use_container_width=True, height=420)

    # Individual Meter Record Inspector
    if not filtered_df.empty:
        st.markdown("### 🔎 Individual Meter Inspector")
        sample_serials = filtered_df["Serial_Number"].head(500).tolist()
        chosen_serial = st.selectbox(
            "Inspect a Meter by Serial Number (showing up to 500 filtered meters)",
            options=sample_serials,
            index=0,
            key="inspector_serial",
        )
        if chosen_serial:
            rec = filtered_df[filtered_df["Serial_Number"] == chosen_serial].iloc[0]
            st.markdown(
                f"**Overall Status:** `{rec['Overall_Status']}` &nbsp;|&nbsp; "
                f"**Match Method:** `{rec.get('Match_Method', 'Serial Number')}` &nbsp;|&nbsp; "
                f"**Priority:** `{rec.get('Priority_Tier', 'Standard')}` &nbsp;|&nbsp; "
                f"**Issues:** `{rec['Issues_List']}`"
            )
            fix_notes = [
                f"**{lbl}:** `{rec.get(col)}`"
                for lbl, col in [
                    ("Suggested HCN Fix", "Suggested_HCN_Fix"),
                    ("Suggested Parcel Fix", "Suggested_Parcel_Fix"),
                    ("Suggested DMA Fix", "Suggested_DMA_Fix"),
                ]
                if rec.get(col, "")
            ]
            if fix_notes:
                st.info(" &nbsp;|&nbsp; ".join(fix_notes))
            insp_rows = []
            for s in result.active_systems:
                insp_rows.append(
                    {
                        "System": s,
                        "Present": "Yes" if rec[f"In_{s}"] else "No",
                        "Raw Serial": rec.get(f"{s}_Serial", ""),
                        "Raw HCN": rec.get(f"{s}_HCN", ""),
                        "Raw Parcel ID": rec.get(f"{s}_Parcel", ""),
                        "Account ID": rec.get(f"{s}_Account", ""),
                        "DMA / DMZ": f"{rec.get(f'{s}_DMA', '')} / {rec.get(f'{s}_DMZ', '')}".strip(" /"),
                        "Lifecycle": rec.get(f"{s}_Lifecycle", ""),
                        "Dup Count": rec.get(f"{s}_Dup_Count", 0),
                        "Source File": rec.get(f"{s}_Source_File", ""),
                        "Source Row": rec.get(f"{s}_Source_Row", ""),
                    }
                )
            st.table(pd.DataFrame(insp_rows))


def render_pivot_builder(
    result: ReconciliationResult, filtered_df: pd.DataFrame
) -> Optional[pd.DataFrame]:
    """Render interactive custom + preset pivot builder and return active custom pivot."""
    st.subheader("Interactive Pivot Table Builder")
    avail_dims = [d for d in PIVOT_DIMENSIONS if d in filtered_df.columns]
    avail_vals = [v for v in PIVOT_VALUE_FIELDS if v in filtered_df.columns]

    c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.1, 1.0])
    with c1:
        rows = st.multiselect(
            "Rows",
            options=avail_dims,
            default=["Overall_Status"] if "Overall_Status" in avail_dims else avail_dims[:1],
            key="piv_rows",
        )
    with c2:
        col_opts = [d for d in avail_dims if d not in rows]
        cols = st.multiselect(
            "Columns (Optional)",
            options=col_opts,
            default=["Presence_Combo"] if "Presence_Combo" in col_opts else [],
            key="piv_cols",
        )
    with c3:
        val_field = st.selectbox("Values", options=avail_vals, index=0, key="piv_val")
    with c4:
        agg = st.selectbox("Aggregation", options=PIVOT_AGGFUNCS, index=0, key="piv_agg")

    custom_piv = build_pivot_table(filtered_df, rows=rows, columns=cols, values=val_field, aggfunc=agg)
    if not custom_piv.empty:
        st.dataframe(custom_piv, use_container_width=True)
        st.download_button(
            "⬇ Download Custom Pivot (CSV)",
            data=custom_piv.to_csv(index=False).encode("utf-8-sig"),
            file_name="custom_water_meter_pivot.csv",
            mime="text/csv",
        )
    else:
        st.info("Select at least one Row dimension to build a custom pivot table.")

    st.markdown("---")
    st.subheader("Pre-Built Management Pivot Summaries")
    presets = build_preset_pivots(result)
    for title, pdf in presets.items():
        if not pdf.empty:
            with st.expander(title.replace("_", " "), expanded=False):
                st.dataframe(pdf, use_container_width=True)

    return custom_piv


def render_spatial_view(
    result: ReconciliationResult, filtered_df: pd.DataFrame
) -> None:
    """Render interactive Madinah PyDeck WebGL map and Spatial QC tables."""
    st.info(result.spatial_note)

    mappable_mask = (
        filtered_df["Latitude"].notna()
        & filtered_df["Longitude"].notna()
        & filtered_df["Latitude"].between(-85, 85)
        & filtered_df["Longitude"].between(-180, 180)
    )
    mappable_count = int(mappable_mask.sum())

    if mappable_count == 0:
        st.warning("No valid geographic coordinates are available to plot on the Madinah map.")
    else:
        max_pts = 20000
        map_cols = [
            "Serial_Number",
            "Overall_Status",
            "Presence_Combo",
            "GIS_HCN",
            "C2M_HCN",
            "Issues_List",
            "Latitude",
            "Longitude",
        ]
        mappable_sub = filtered_df.loc[mappable_mask, map_cols]
        if mappable_count > max_pts:
            st.caption(
                f"Sampling {max_pts:,} of {mappable_count:,} mappable meters for smooth WebGL map rendering."
            )
            plot_df = mappable_sub.sample(n=max_pts, random_state=42).copy()
        else:
            plot_df = mappable_sub.copy()

        plot_df["color"] = plot_df["Overall_Status"].map(_status_rgb)
        center_lat = float(plot_df["Latitude"].median())
        center_lon = float(plot_df["Longitude"].median())

        layer = pdk.Layer(
            "ScatterplotLayer",
            data=plot_df.fillna(""),
            get_position="[Longitude, Latitude]",
            get_fill_color="color",
            get_radius=18,
            radius_min_pixels=3,
            radius_max_pixels=12,
            pickable=True,
            auto_highlight=True,
        )
        view_state = pdk.ViewState(
            latitude=center_lat, longitude=center_lon, zoom=12, pitch=0
        )
        tooltip = {
            "html": (
                "<b>Serial:</b> {Serial_Number}<br/>"
                "<b>Status:</b> {Overall_Status}<br/>"
                "<b>Presence:</b> {Presence_Combo}<br/>"
                "<b>GIS HCN:</b> {GIS_HCN} | <b>C2M HCN:</b> {C2M_HCN}<br/>"
                "<b>Issues:</b> {Issues_List}"
            ),
            "style": {"backgroundColor": "#1B4F72", "color": "white", "fontSize": "12px"},
        }
        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view_state,
                tooltip=tooltip,
                map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
            ),
            use_container_width=True,
        )
        st.caption(
            "Legend: 🟢 Green = Fully Matched | 🔴 Red = Missing in System | 🟠 Orange = Attribute Mismatch / Multiple Issues | 🟣 Purple = Spatial Discrepancy"
        )

    st.markdown("### Spatial Quality & Coordinate Discrepancy Audit")
    sp_df = result.spatial_discrepancies_df
    if sp_df.empty:
        st.success("No spatial anomalies detected.")
    else:
        st.warning(f"Detected **{len(sp_df):,}** spatial discrepancy record(s).")
        st.dataframe(sp_df.head(1000), use_container_width=True)
        if len(sp_df) <= 5000:
            st.download_button(
                "⬇ Download Spatial Discrepancies (CSV)",
                data=sp_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="spatial_discrepancies.csv",
                mime="text/csv",
            )
        else:
            if st.button("Prepare Spatial Discrepancies CSV", key="prep_sp_csv"):
                st.session_state["sp_csv_bytes"] = sp_df.to_csv(index=False).encode("utf-8-sig")
            if st.session_state.get("sp_csv_bytes"):
                st.download_button(
                    "⬇ Download Spatial Discrepancies (CSV)",
                    data=st.session_state["sp_csv_bytes"],
                    file_name="spatial_discrepancies.csv",
                    mime="text/csv",
                )
