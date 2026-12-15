"""Water Meter GIS - WMS - C2M Gap Analysis & Reconciliation Web Application."""

from __future__ import annotations

import gc
import os
from datetime import datetime
from typing import Any, Optional

import pandas as pd
import streamlit as st

from src.analyzer import ReconciliationOptions, ReconciliationResult, run_reconciliation
from src.cleaner import NormalizationConfig
from src.dashboard import (
    render_executive_overview,
    render_filter_bar,
    render_gap_explorer,
    render_pivot_builder,
    render_spatial_view,
)
from src.excel_exporter import generate_excel_report
from src.field_mapping import (
    SystemMapping,
    auto_suggest_mapping,
    export_mapping_template,
    filter_mapping_to_columns,
    import_mapping_template,
)
from src.loaders import (
    CSV_DELIMITERS,
    CSV_ENCODINGS,
    DEFAULT_CRS,
    DataIngestionError,
    FileInspection,
    cleanup_temp_dir,
    concat_system_frames,
    get_session_temp_dir,
    inspect_uploaded_file,
    load_dataframe_from_inspection,
)
from src.pdf_exporter import generate_pdf_report
from src.sample_data import generate_sample_madinah_datasets
from src.spatial import SpatialConfig
from src.validator import validate_inputs

st.set_page_config(
    page_title="Water Meter GIS-C2M-WMS Reconciliation",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SYSTEMS = ["GIS", "WMS", "C2M"]
CRS_PRESETS = [
    "EPSG:32637",  # WGS 84 / UTM Zone 37N (Madinah)
    "EPSG:32638",  # WGS 84 / UTM Zone 38N
    "EPSG:32636",  # WGS 84 / UTM Zone 36N
    "EPSG:4326",   # WGS 84 Geographic
    "EPSG:3857",   # Web Mercator
]


def _init_session_state() -> None:
    if "temp_dir" not in st.session_state:
        st.session_state["temp_dir"] = get_session_temp_dir()
    if "inspections" not in st.session_state:
        st.session_state["inspections"] = {}  # {sys_name: {sig: FileInspection}}
    if "demo_mode" not in st.session_state:
        st.session_state["demo_mode"] = False
    if "demo_dfs" not in st.session_state:
        st.session_state["demo_dfs"] = {}
    if "demo_mappings" not in st.session_state:
        st.session_state["demo_mappings"] = {}
    if "imported_template" not in st.session_state:
        st.session_state["imported_template"] = {}
    if "reconciliation_result" not in st.session_state:
        st.session_state["reconciliation_result"] = None
    if "uploaded_names" not in st.session_state:
        st.session_state["uploaded_names"] = {}
    if "custom_pivot" not in st.session_state:
        st.session_state["custom_pivot"] = None


def _clear_session() -> None:
    cleanup_temp_dir(st.session_state.get("temp_dir"))
    for key in [
        "inspections",
        "demo_mode",
        "demo_dfs",
        "demo_mappings",
        "imported_template",
        "reconciliation_result",
        "uploaded_names",
        "custom_pivot",
    ]:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state["temp_dir"] = get_session_temp_dir()
    st.cache_data.clear()
    gc.collect()


@st.cache_data(show_spinner="Loading dataset...", max_entries=12)
def _cached_load_file(
    temp_path: str,
    file_name: str,
    extension: str,
    kind: str,
    size_bytes: int,
    resolved_spatial_path: Optional[str],
    detected_crs: Optional[str],
    layer_name: Optional[str],
    sheet_name: Optional[str],
    header_row: int,
    encoding: str,
    delimiter: str,
    crs_override: Optional[str],
    nrows_preview: Optional[int] = None,
) -> pd.DataFrame:
    insp = FileInspection(
        file_name=file_name,
        temp_path=temp_path,
        extension=extension,
        kind=kind,
        size_bytes=size_bytes,
        detected_crs=detected_crs,
        resolved_spatial_path=resolved_spatial_path,
        detected_encoding=encoding,
        detected_delimiter=delimiter,
    )
    return load_dataframe_from_inspection(
        insp,
        layer_name=layer_name,
        sheet_name=sheet_name,
        header_row=header_row,
        encoding=encoding,
        delimiter=delimiter,
        crs_override=crs_override,
        nrows_preview=nrows_preview,
    )


def _format_bytes(size: int) -> str:
    if size >= 1024**3:
        return f"{size / (1024**3):.2f} GB"
    if size >= 1024**2:
        return f"{size / (1024**2):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _render_header() -> None:
    st.markdown(
        """
        <div style="background:linear-gradient(90deg,#1B4F72 0%,#2E86C1 100%);
                    padding:18px 22px;border-radius:10px;color:white;margin-bottom:14px;">
            <h2 style="margin:0;color:white;">💧 Water Meter GIS – WMS – C2M Reconciliation & Gap Analyzer</h2>
            <p style="margin:4px 0 0 0;font-size:0.92rem;color:#E2E8F0;">
                Enterprise 2-Way & 3-Way Data Reconciliation | UTM Zone 37N (Madinah) Spatial QC | Up to 1 GB File Uploads
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([2.2, 1.1, 1.1])
    with c1:
        st.caption(
            "🔒 **Privacy Notice:** Uploaded files are processed strictly in ephemeral session storage "
            "and automatically discarded when cleared or when your session ends."
        )
    with c2:
        if st.button("🚀 Load Sample Madinah Data", use_container_width=True, type="secondary"):
            dfs, maps = generate_sample_madinah_datasets(n_base=300, seed=42)
            st.session_state["demo_mode"] = True
            st.session_state["demo_dfs"] = dfs
            st.session_state["demo_mappings"] = maps
            st.session_state["uploaded_names"] = {
                s: [f"Sample_Madinah_{s}.csv"] for s in SYSTEMS
            }
            st.session_state["reconciliation_result"] = None
            st.rerun()
    with c3:
        if st.button("🧹 Clear Session & Free Memory", use_container_width=True):
            _clear_session()
            st.rerun()


def _render_mapping_controls(
    sys_name: str, columns: list[str]
) -> SystemMapping:
    """Render intuitive auto-suggested field mapping controls for one system."""
    clean_cols = [c for c in columns if not c.startswith("_")]
    options = ["— Not Mapped —"] + clean_cols

    # Determine starting defaults (demo -> imported template -> auto-suggest)
    if st.session_state.get("demo_mode") and sys_name in st.session_state["demo_mappings"]:
        base_map = st.session_state["demo_mappings"][sys_name]
        confs = {k: 1.0 for k in ["Serial_Number", "HCN", "Parcel_ID"]}
    elif sys_name in st.session_state.get("imported_template", {}):
        base_map = filter_mapping_to_columns(
            st.session_state["imported_template"][sys_name], clean_cols
        )
        confs = {}
    else:
        base_map, confs = auto_suggest_mapping(clean_cols)

    def _idx(col_val: Optional[str]) -> int:
        if col_val and col_val in clean_cols:
            return clean_cols.index(col_val) + 1
        return 0

    def _lbl(title: str, field_key: str) -> str:
        c = confs.get(field_key, 0.0)
        if c >= 0.85:
            return f"{title} ✨"
        return title

    serial_sel = st.selectbox(
        _lbl("Serial Number (Required)*", "Serial_Number"),
        options=options,
        index=_idx(base_map.Serial_Number),
        key=f"map_{sys_name}_serial",
    )
    hcn_sel = st.selectbox(
        _lbl("HCN (House Connection No.)", "HCN"),
        options=options,
        index=_idx(base_map.HCN),
        key=f"map_{sys_name}_hcn",
    )
    parcel_sel = st.selectbox(
        _lbl("Parcel ID", "Parcel_ID"),
        options=options,
        index=_idx(base_map.Parcel_ID),
        key=f"map_{sys_name}_parcel",
    )
    group_sel = st.selectbox(
        _lbl("Zone / District / Group (Optional)", "Group_Field"),
        options=options,
        index=_idx(base_map.Group_Field),
        key=f"map_{sys_name}_group",
    )

    with st.expander("Utility Identity, DMA/DMZ & Lifecycle Mappings (Optional)", expanded=False):
        acct_sel = st.selectbox(
            _lbl("Account ID (for WMS↔C2M Chain)", "Account_ID"),
            options=options,
            index=_idx(base_map.Account_ID),
            key=f"map_{sys_name}_acct",
        )
        dma_sel = st.selectbox(
            _lbl("DMA (District Metering Area)", "DMA"),
            options=options,
            index=_idx(base_map.DMA),
            key=f"map_{sys_name}_dma",
        )
        dmz_sel = st.selectbox(
            _lbl("DMZ (District Metering Zone)", "DMZ"),
            options=options,
            index=_idx(base_map.DMZ),
            key=f"map_{sys_name}_dmz",
        )
        lc_sel = st.selectbox(
            _lbl("Lifecycle / Customer Status", "Lifecycle_Status"),
            options=options,
            index=_idx(base_map.Lifecycle_Status),
            key=f"map_{sys_name}_lc",
        )

    with st.expander("Coordinate & Extra Field Mappings (Optional)", expanded=False):
        x_sel = st.selectbox(
            "X Coordinate / Easting",
            options=options,
            index=_idx(base_map.X_Coord),
            key=f"map_{sys_name}_x",
        )
        y_sel = st.selectbox(
            "Y Coordinate / Northing",
            options=options,
            index=_idx(base_map.Y_Coord),
            key=f"map_{sys_name}_y",
        )
        lat_sel = st.selectbox(
            "Latitude (WGS84)",
            options=options,
            index=_idx(base_map.Latitude),
            key=f"map_{sys_name}_lat",
        )
        lon_sel = st.selectbox(
            "Longitude (WGS84)",
            options=options,
            index=_idx(base_map.Longitude),
            key=f"map_{sys_name}_lon",
        )
        extra_opts = [
            c
            for c in clean_cols
            if c
            not in {
                serial_sel,
                hcn_sel,
                parcel_sel,
                acct_sel,
                dma_sel,
                dmz_sel,
                lc_sel,
                group_sel,
                x_sel,
                y_sel,
                lat_sel,
                lon_sel,
            }
        ]
        extra_sel = st.multiselect(
            "Additional Fields to Compare",
            options=extra_opts,
            default=[c for c in base_map.Additional_Fields if c in extra_opts],
            key=f"map_{sys_name}_extra",
        )

    def _val(s: str) -> Optional[str]:
        return None if s == "— Not Mapped —" else s

    return SystemMapping(
        Serial_Number=_val(serial_sel),
        HCN=_val(hcn_sel),
        Parcel_ID=_val(parcel_sel),
        Account_ID=_val(acct_sel),
        DMA=_val(dma_sel),
        DMZ=_val(dmz_sel),
        Lifecycle_Status=_val(lc_sel),
        X_Coord=_val(x_sel),
        Y_Coord=_val(y_sel),
        Latitude=_val(lat_sel),
        Longitude=_val(lon_sel),
        Group_Field=_val(group_sel),
        Additional_Fields=extra_sel,
    )


def main() -> None:
    _init_session_state()
    _render_header()

    setup_expanded = st.session_state["reconciliation_result"] is None
    with st.expander(
        "🧭 Guided Setup Wizard (Upload → Configure Layers/Sheets → Map Fields → Run)",
        expanded=setup_expanded,
    ):
        # ------------------------------------------------------------------
        # STEP 1: Upload Datasets (up to 1 GB per file)
        # ------------------------------------------------------------------
        st.markdown("### Step 1: Upload System Datasets (2-Way or 3-Way, up to 1 GB per file)")
        if st.session_state["demo_mode"]:
            st.success(
                "✅ **Demo Mode Active:** Synthetic Madinah GIS, WMS, and C2M datasets (300+ meters with realistic gaps, mismatches, duplicates & spatial anomalies) are loaded. You can inspect mappings below or click **Run Reconciliation Analysis**."
            )

        up_cols = st.columns(3)
        system_inspections: dict[str, list[FileInspection]] = {s: [] for s in SYSTEMS}

        for idx, sys_name in enumerate(SYSTEMS):
            with up_cols[idx]:
                st.markdown(f"**{sys_name} Dataset**")
                hint = (
                    "Geodatabase (.gdb.zip), Shapefile (.shp.zip), .gpkg, .geojson, Excel, CSV"
                    if sys_name == "GIS"
                    else "Excel (.xlsx/.xls/.xlsb), CSV, or Spatial (.gpkg/.shp.zip)"
                )
                uploaded_list = st.file_uploader(
                    f"Upload {sys_name} file(s)",
                    type=["zip", "gpkg", "geojson", "json", "xlsx", "xls", "xlsb", "csv", "txt"],
                    accept_multiple_files=True,
                    help=f"Accepted: {hint}. Max 1 GB per file.",
                    key=f"uploader_{sys_name}",
                )
                if uploaded_list:
                    st.session_state["demo_mode"] = False
                    sys_cache = st.session_state["inspections"].setdefault(sys_name, {})
                    for uf in uploaded_list:
                        sig = f"{uf.name}::{uf.size}"
                        if sig not in sys_cache:
                            try:
                                with st.spinner(f"Inspecting {uf.name} ({_format_bytes(uf.size)})..."):
                                    sys_cache[sig] = inspect_uploaded_file(
                                        uf, uf.name, st.session_state["temp_dir"]
                                    )
                            except DataIngestionError as exc:
                                st.error(f"{sys_name} Error: {exc}")
                                continue
                        insp = sys_cache[sig]
                        system_inspections[sys_name].append(insp)
                        st.caption(f"📄 `{insp.file_name}` ({_format_bytes(insp.size_bytes)}) — {insp.kind.upper()}")
                        for w in insp.warnings:
                            st.warning(w)

        # ------------------------------------------------------------------
        # STEP 2: Select Layers / Sheets / Encoding & Preview
        # ------------------------------------------------------------------
        loaded_raw_dfs: dict[str, pd.DataFrame] = {}
        file_load_specs: dict[str, list[dict[str, Any]]] = {}

        if st.session_state["demo_mode"]:
            loaded_raw_dfs = dict(st.session_state["demo_dfs"])
            with st.expander("Step 2: Preview Loaded Sample Datasets", expanded=False):
                p_cols = st.columns(3)
                for i, sys_name in enumerate(SYSTEMS):
                    with p_cols[i]:
                        df_s = loaded_raw_dfs[sys_name]
                        st.markdown(f"**{sys_name}** ({len(df_s):,} rows)")
                        show_c = [c for c in df_s.columns if not c.startswith("_")]
                        st.dataframe(df_s[show_c].head(5), use_container_width=True)
        else:
            any_uploaded = any(len(v) > 0 for v in system_inspections.values())
            if any_uploaded:
                st.markdown("---")
                st.markdown("### Step 2: Select Feature Classes, Worksheets, CRS & Preview")
                uploaded_names: dict[str, list[str]] = {}

                for sys_name in SYSTEMS:
                    insps = system_inspections[sys_name]
                    if not insps:
                        continue
                    uploaded_names[sys_name] = [i.file_name for i in insps]
                    preview_frames: list[pd.DataFrame] = []
                    specs_for_sys: list[dict[str, Any]] = []

                    with st.expander(f"⚙️ {sys_name} File Options & Data Preview ({len(insps)} file(s))", expanded=True):
                        for f_idx, insp in enumerate(insps):
                            st.markdown(f"**File {f_idx + 1}: `{insp.file_name}`**")
                            layer_sel: Optional[str] = None
                            sheet_sel: Optional[str] = None
                            header_row = 1
                            enc = insp.detected_encoding
                            delim = insp.detected_delimiter
                            crs_override: Optional[str] = None

                            opts_cols = st.columns(4)
                            if insp.kind in {"gdb", "gpkg"}:
                                layer_names = [l["name"] for l in insp.layers]
                                with opts_cols[0]:
                                    layer_sel = st.selectbox(
                                        "Select Layer / Feature Class",
                                        options=layer_names,
                                        key=f"layer_{sys_name}_{f_idx}_{insp.file_name}",
                                    )
                                layer_info = next((l for l in insp.layers if l["name"] == layer_sel), {})
                                with opts_cols[1]:
                                    st.caption(
                                        f"Geometry: `{layer_info.get('geometry_type', 'Unknown')}`\n\n"
                                        f"Features: `{layer_info.get('features', 'Unknown')}`"
                                    )
                                with opts_cols[2]:
                                    crs_opts = ["Auto-Detect"] + CRS_PRESETS
                                    crs_pick = st.selectbox(
                                        "Source CRS",
                                        options=crs_opts,
                                        index=0 if insp.detected_crs else 1,
                                        key=f"crs_{sys_name}_{f_idx}_{insp.file_name}",
                                    )
                                    crs_override = None if crs_pick == "Auto-Detect" else crs_pick

                            elif insp.kind in {"shp", "geojson"}:
                                with opts_cols[0]:
                                    crs_opts = ["Auto-Detect"] + CRS_PRESETS
                                    crs_pick = st.selectbox(
                                        "Source CRS",
                                        options=crs_opts,
                                        index=0 if not insp.crs_missing else 1,
                                        key=f"crs_{sys_name}_{f_idx}_{insp.file_name}",
                                    )
                                    crs_override = None if crs_pick == "Auto-Detect" else crs_pick

                            elif insp.kind == "excel":
                                with opts_cols[0]:
                                    sheet_sel = st.selectbox(
                                        "Select Worksheet",
                                        options=insp.sheets,
                                        key=f"sheet_{sys_name}_{f_idx}_{insp.file_name}",
                                    )
                                with opts_cols[1]:
                                    header_row = st.number_input(
                                        "Header Row (1-based)",
                                        min_value=1,
                                        max_value=50,
                                        value=1,
                                        key=f"hdr_{sys_name}_{f_idx}_{insp.file_name}",
                                    )

                            elif insp.kind == "csv":
                                with opts_cols[0]:
                                    enc_idx = (
                                        CSV_ENCODINGS.index(insp.detected_encoding)
                                        if insp.detected_encoding in CSV_ENCODINGS
                                        else 0
                                    )
                                    enc = st.selectbox(
                                        "Encoding",
                                        options=CSV_ENCODINGS,
                                        index=enc_idx,
                                        key=f"enc_{sys_name}_{f_idx}_{insp.file_name}",
                                    )
                                with opts_cols[1]:
                                    delim_idx = (
                                        CSV_DELIMITERS.index(insp.detected_delimiter)
                                        if insp.detected_delimiter in CSV_DELIMITERS
                                        else 0
                                    )
                                    delim = st.selectbox(
                                        "Delimiter",
                                        options=CSV_DELIMITERS,
                                        format_func=lambda d: "\\t (Tab)" if d == "\t" else d,
                                        index=delim_idx,
                                        key=f"delim_{sys_name}_{f_idx}_{insp.file_name}",
                                    )
                                with opts_cols[2]:
                                    header_row = st.number_input(
                                        "Header Row (1-based)",
                                        min_value=1,
                                        max_value=50,
                                        value=1,
                                        key=f"hdr_{sys_name}_{f_idx}_{insp.file_name}",
                                    )

                            try:
                                df_prev = _cached_load_file(
                                    temp_path=insp.temp_path,
                                    file_name=insp.file_name,
                                    extension=insp.extension,
                                    kind=insp.kind,
                                    size_bytes=insp.size_bytes,
                                    resolved_spatial_path=insp.resolved_spatial_path,
                                    detected_crs=insp.detected_crs,
                                    layer_name=layer_sel,
                                    sheet_name=sheet_sel,
                                    header_row=int(header_row),
                                    encoding=enc,
                                    delimiter=delim,
                                    crs_override=crs_override,
                                    nrows_preview=25,
                                )
                                preview_frames.append(df_prev)
                                specs_for_sys.append(
                                    {
                                        "insp": insp,
                                        "layer_name": layer_sel,
                                        "sheet_name": sheet_sel,
                                        "header_row": int(header_row),
                                        "encoding": enc,
                                        "delimiter": delim,
                                        "crs_override": crs_override,
                                    }
                                )
                                show_c = [c for c in df_prev.columns if not c.startswith("_")]
                                st.caption(
                                    f"Preview ready ({len(show_c)} columns; full dataset loads when you click Run)"
                                )
                                st.dataframe(df_prev[show_c].head(5), use_container_width=True)
                            except DataIngestionError as exc:
                                st.error(f"Error loading `{insp.file_name}`: {exc}")

                    if preview_frames:
                        loaded_raw_dfs[sys_name] = concat_system_frames(preview_frames)
                        file_load_specs[sys_name] = specs_for_sys

                st.session_state["uploaded_names"] = uploaded_names

        # ------------------------------------------------------------------
        # STEP 3: Smart Field Mapping + JSON Templates
        # ------------------------------------------------------------------
        active_systems = [s for s in SYSTEMS if s in loaded_raw_dfs]
        user_mappings: dict[str, SystemMapping] = {}

        if len(active_systems) >= 1:
            st.markdown("---")
            st.markdown("### Step 3: Intelligent Field Mapping (Auto-Suggested ✨)")

            t_col1, t_col2 = st.columns([2, 1])
            with t_col1:
                tmpl_file = st.file_uploader(
                    "Optional: Upload Saved Mapping Template (.json)",
                    type=["json"],
                    key="mapping_template_uploader",
                )
                if tmpl_file is not None:
                    try:
                        parsed_tmpl = import_mapping_template(tmpl_file.getvalue().decode("utf-8"))
                        st.session_state["imported_template"] = parsed_tmpl
                        st.success("Mapping template loaded! Fields updated below.")
                    except Exception as exc:
                        st.error(f"Template error: {exc}")

            map_cols = st.columns(len(active_systems))
            for i, sys_name in enumerate(active_systems):
                with map_cols[i]:
                    st.markdown(f"#### {sys_name} Fields")
                    user_mappings[sys_name] = _render_mapping_controls(
                        sys_name, list(loaded_raw_dfs[sys_name].columns)
                    )

            with t_col2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                st.download_button(
                    "💾 Save Mapping Template (.json)",
                    data=export_mapping_template(user_mappings),
                    file_name="water_meter_mapping_template.json",
                    mime="application/json",
                    use_container_width=True,
                )

        # ------------------------------------------------------------------
        # STEP 4: Normalization, Spatial Settings & Run Reconciliation
        # ------------------------------------------------------------------
        if len(active_systems) >= 2:
            st.markdown("---")
            st.markdown("### Step 4: Normalization, Spatial Tolerances & Run Reconciliation")

            r_c1, r_c2 = st.columns(2)
            with r_c1:
                st.markdown("**Identifier Normalization Rules**")
                trim_ws = st.checkbox("Trim leading/trailing whitespace", value=True)
                case_ins = st.checkbox("Case-insensitive matching (UPPERCASE)", value=True)
                strip_zeros = st.checkbox(
                    "Strip leading zeros for matching (flags formatting diffs separately)",
                    value=True,
                )
                strip_dashes = st.checkbox("Remove spaces and dashes (-)", value=False)
                st.markdown("**Two-Pass Matching Rules**")
                use_hcn_parcel_fallback = st.checkbox(
                    "Enable Secondary HCN + Parcel Fallback (detect meter replacements / Serial Mismatch Only)",
                    value=True,
                )
                use_account_chain = st.checkbox(
                    "Enable Account ID Chain Linkage (WMS ↔ C2M)",
                    value=True,
                )
            with r_c2:
                st.markdown("**Spatial Reference & Distance Thresholds (Madinah UTM 37N)**")
                sp_crs = st.selectbox(
                    "Default Tabular / Project CRS", options=CRS_PRESETS, index=0
                )
                th_c1, th_c2 = st.columns(2)
                acc_m = th_c1.number_input("Acceptable Distance (m)", min_value=0.0, value=1.0, step=0.5)
                warn_m = th_c2.number_input("Warning Threshold (m)", min_value=0.5, value=5.0, step=0.5)
                include_coord_dist_status = st.checkbox(
                    "Count cross-system coordinate distance (> Warning m) in Overall_Status",
                    value=False,
                    help="Uncheck when WMS/C2M uses parcel centroids instead of meter-box coordinates; distances are still audited in Spatial QC.",
                )
                with st.expander("Madinah Province Bounding Box (EPSG:32637)", expanded=False):
                    b1, b2, b3, b4 = st.columns(4)
                    min_x = b1.number_input("Min Easting", value=310000.0)
                    max_x = b2.number_input("Max Easting", value=820000.0)
                    min_y = b3.number_input("Min Northing", value=2480000.0)
                    max_y = b4.number_input("Max Northing", value=3160000.0)

            norm_cfg = NormalizationConfig(
                trim_whitespace=trim_ws,
                case_insensitive=case_ins,
                strip_leading_zeros=strip_zeros,
                remove_dashes_spaces=strip_dashes,
            )
            spatial_cfg = SpatialConfig(
                crs=sp_crs,
                min_x=min_x,
                max_x=max_x,
                min_y=min_y,
                max_y=max_y,
                acceptable_dist_m=acc_m,
                warning_dist_m=warn_m,
            )

            run_clicked = st.button(
                "▶ Run Reconciliation Analysis",
                type="primary",
                use_container_width=True,
            )
            if run_clicked:
                with st.status("Loading Full Datasets & Running Reconciliation...", expanded=True) as status:
                    if not st.session_state["demo_mode"] and file_load_specs:
                        st.write("Reading full datasets into memory...")
                        full_raw_dfs: dict[str, pd.DataFrame] = {}
                        for sys_n, spec_list in file_load_specs.items():
                            sys_frames: list[pd.DataFrame] = []
                            for sp in spec_list:
                                i_obj = sp["insp"]
                                sys_frames.append(
                                    _cached_load_file(
                                        temp_path=i_obj.temp_path,
                                        file_name=i_obj.file_name,
                                        extension=i_obj.extension,
                                        kind=i_obj.kind,
                                        size_bytes=i_obj.size_bytes,
                                        resolved_spatial_path=i_obj.resolved_spatial_path,
                                        detected_crs=i_obj.detected_crs,
                                        layer_name=sp["layer_name"],
                                        sheet_name=sp["sheet_name"],
                                        header_row=sp["header_row"],
                                        encoding=sp["encoding"],
                                        delimiter=sp["delimiter"],
                                        crs_override=sp["crs_override"],
                                        nrows_preview=None,
                                    )
                                )
                            if sys_frames:
                                full_raw_dfs[sys_n] = concat_system_frames(sys_frames)
                    else:
                        full_raw_dfs = loaded_raw_dfs

                    val_report = validate_inputs(full_raw_dfs, user_mappings)
                    for w in val_report.warnings:
                        st.warning(w)
                    if not val_report.is_valid:
                        status.update(label="Validation failed", state="error", expanded=True)
                        for err in val_report.errors:
                            st.error(err)
                    else:
                        st.write("Normalizing Serial Numbers, HCNs, Parcel IDs & DMAs...")
                        st.write("Executing Two-Pass Reconciliation, Duplicate & Cardinality Audits...")
                        st.write("Evaluating Madinah EPSG:32637 Spatial Integrity...")
                        res = run_reconciliation(
                            full_raw_dfs,
                            user_mappings,
                            norm_cfg,
                            spatial_cfg,
                            options=ReconciliationOptions(
                                enable_account_chain=use_account_chain,
                                enable_secondary_hcn_parcel_match=use_hcn_parcel_fallback,
                                include_coord_distance_in_status=include_coord_dist_status,
                            ),
                        )
                        st.session_state["reconciliation_result"] = res
                        st.session_state.pop("excel_bytes", None)
                        st.session_state.pop("pdf_bytes", None)
                        st.session_state.pop("master_csv_bytes", None)
                        status.update(
                            label=f"Reconciliation Complete: {res.kpis['total_unique_meters']:,} unique meters analyzed!",
                            state="complete",
                            expanded=False,
                        )
                        st.rerun()
        elif len(active_systems) == 1:
            st.info("Upload at least one more system dataset (e.g., C2M or WMS) to enable reconciliation.")

    # ------------------------------------------------------------------
    # POST-RUN INTERACTIVE DASHBOARD & EXPORTS
    # ------------------------------------------------------------------
    result: Optional[ReconciliationResult] = st.session_state.get("reconciliation_result")
    if result is None:
        if not st.session_state["demo_mode"] and not any(
            st.session_state.get("inspections", {}).values()
        ):
            st.info(
                "👆 Upload your **GIS**, **WMS**, and/or **C2M** datasets above, or click **🚀 Load Sample Madinah Data** to explore the full application immediately."
            )
        return

    filtered_df = render_filter_bar(result)

    tabs = st.tabs(
        [
            "📊 Executive Overview",
            "🔍 Meter-Level Gap Explorer",
            "🧮 Interactive Pivot Builder",
            "🗺️ Spatial Map & QC (Madinah)",
            "📥 Reports & Exports",
        ]
    )

    with tabs[0]:
        render_executive_overview(result, filtered_df)

    with tabs[1]:
        render_gap_explorer(result, filtered_df)

    with tabs[2]:
        custom_piv = render_pivot_builder(result, filtered_df)
        st.session_state["custom_pivot"] = custom_piv

    with tabs[3]:
        render_spatial_view(result, filtered_df)

    with tabs[4]:
        st.subheader("Download Executive & Technical Reports")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dl1, dl2, dl3 = st.columns(3)

        with dl1:
            st.markdown("#### 📗 Multi-Sheet Excel Report")
            st.caption(
                "Includes Executive Summary + Bar Chart, Pivot Analysis, Master Pivot Table (`ListObject`), "
                "Master Reconciliation, all pairwise missing sheets, HCN/Parcel mismatches, Duplicates, Data Quality & Spatial Discrepancies."
            )
            if st.button("Prepare Excel Workbook (.xlsx)", use_container_width=True):
                with st.spinner("Generating styled multi-sheet Excel report..."):
                    st.session_state["excel_bytes"] = generate_excel_report(
                        result, custom_pivot=st.session_state.get("custom_pivot")
                    )
            if "excel_bytes" in st.session_state and st.session_state["excel_bytes"]:
                st.download_button(
                    label="⬇ Download Excel Report (.xlsx)",
                    data=st.session_state["excel_bytes"],
                    file_name=f"Water_Meter_Reconciliation_{ts}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )

        with dl2:
            st.markdown("#### 📕 Executive PDF Report")
            st.caption(
                "Management-ready summary with KPI table, high-DPI Matplotlib charts, missing meter analysis, "
                "HCN/Parcel conflict samples, spatial summary, and corrective action recommendations."
            )
            if st.button("Prepare PDF Report (.pdf)", use_container_width=True):
                with st.spinner("Generating executive PDF report..."):
                    st.session_state["pdf_bytes"] = generate_pdf_report(
                        result,
                        uploaded_file_names=st.session_state.get("uploaded_names"),
                    )
            if "pdf_bytes" in st.session_state and st.session_state["pdf_bytes"]:
                st.download_button(
                    label="⬇ Download PDF Report (.pdf)",
                    data=st.session_state["pdf_bytes"],
                    file_name=f"Water_Meter_Executive_Report_{ts}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )

        with dl3:
            st.markdown("#### 📄 Master Reconciliation CSV")
            st.caption(
                "Complete unified meter-level reconciliation table (UTF-8 with BOM for Excel Arabic compatibility)."
            )
            if st.button("Prepare Master CSV (.csv)", use_container_width=True):
                with st.spinner("Exporting Master Reconciliation CSV..."):
                    st.session_state["master_csv_bytes"] = result.master_df.to_csv(index=False).encode("utf-8-sig")
            if "master_csv_bytes" in st.session_state and st.session_state["master_csv_bytes"]:
                st.download_button(
                    label="⬇ Download Master CSV (.csv)",
                    data=st.session_state["master_csv_bytes"],
                    file_name=f"Master_Reconciliation_{ts}.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
