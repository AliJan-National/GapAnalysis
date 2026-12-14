"""Core 2-way / 3-way Water Meter Reconciliation, Duplicate & Gap Analysis Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.cleaner import NormalizationConfig, prepare_system_dataframe
from src.field_mapping import SystemMapping
from src.spatial import (
    SpatialConfig,
    audit_system_spatial,
    compute_cross_system_distances,
    resolve_tabular_coordinates,
)

CANONICAL_SYSTEMS = ["GIS", "WMS", "C2M"]


@dataclass
class ReconciliationResult:
    """Complete, auditable output from a reconciliation run."""

    active_systems: list[str]
    master_df: pd.DataFrame
    kpis: dict[str, Any]
    presence_breakdown: pd.DataFrame
    issue_breakdown: pd.DataFrame
    status_breakdown: pd.DataFrame
    pairwise_gaps: dict[str, pd.DataFrame]
    hcn_mismatches: pd.DataFrame
    parcel_mismatches: pd.DataFrame
    duplicates_df: pd.DataFrame
    cardinality_conflicts_df: pd.DataFrame
    data_quality_df: pd.DataFrame
    spatial_discrepancies_df: pd.DataFrame
    multiple_issues_df: pd.DataFrame
    cross_system_spatial_possible: bool
    spatial_note: str
    system_row_counts: dict[str, int] = field(default_factory=dict)


def _find_duplicates_and_cardinality(
    std_df: pd.DataFrame, system_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify duplicate Serials/HCNs/Parcels and 1-to-many cardinality conflicts."""
    valid_serial = std_df.loc[~std_df["_serial_missing"]].copy()
    dup_frames: list[pd.DataFrame] = []
    card_frames: list[pd.DataFrame] = []

    if not valid_serial.empty:
        # 1. Duplicate Serial Numbers
        dup_s_mask = valid_serial["_norm_serial"].duplicated(keep=False)
        if dup_s_mask.any():
            sub = valid_serial.loc[dup_s_mask]
            dup_frames.append(
                pd.DataFrame(
                    {
                        "System": system_name,
                        "Duplicate_Type": "Duplicate Serial Number",
                        "Duplicate_Key": sub["_norm_serial"],
                        "Serial_Number": sub["_raw_serial"],
                        "HCN": sub["_raw_hcn"],
                        "Parcel_ID": sub["_raw_parcel"],
                        "Source_File": sub["_source_file"],
                        "Source_Row": sub["_source_row"],
                    }
                )
            )

        # 2. Duplicate HCNs
        valid_hcn = valid_serial.loc[~valid_serial["_hcn_missing"]]
        if not valid_hcn.empty:
            dup_h_mask = valid_hcn["_norm_hcn"].duplicated(keep=False)
            if dup_h_mask.any():
                sub = valid_hcn.loc[dup_h_mask]
                dup_frames.append(
                    pd.DataFrame(
                        {
                            "System": system_name,
                            "Duplicate_Type": "Duplicate HCN",
                            "Duplicate_Key": sub["_norm_hcn"],
                            "Serial_Number": sub["_raw_serial"],
                            "HCN": sub["_raw_hcn"],
                            "Parcel_ID": sub["_raw_parcel"],
                            "Source_File": sub["_source_file"],
                            "Source_Row": sub["_source_row"],
                        }
                    )
                )

        # 3. Duplicate Parcel IDs
        valid_parcel = valid_serial.loc[~valid_serial["_parcel_missing"]]
        if not valid_parcel.empty:
            dup_p_mask = valid_parcel["_norm_parcel"].duplicated(keep=False)
            if dup_p_mask.any():
                sub = valid_parcel.loc[dup_p_mask]
                dup_frames.append(
                    pd.DataFrame(
                        {
                            "System": system_name,
                            "Duplicate_Type": "Duplicate Parcel ID",
                            "Duplicate_Key": sub["_norm_parcel"],
                            "Serial_Number": sub["_raw_serial"],
                            "HCN": sub["_raw_hcn"],
                            "Parcel_ID": sub["_raw_parcel"],
                            "Source_File": sub["_source_file"],
                            "Source_Row": sub["_source_row"],
                        }
                    )
                )

        # 4. Cardinality: 1 Serial -> Multiple HCNs
        if not valid_hcn.empty:
            s_to_h = valid_hcn.groupby("_norm_serial")["_norm_hcn"].nunique()
            multi_h_keys = s_to_h[s_to_h > 1].index
            if len(multi_h_keys) > 0:
                sub = valid_hcn[valid_hcn["_norm_serial"].isin(multi_h_keys)]
                agg = (
                    sub.groupby("_norm_serial")
                    .agg(
                        Distinct_Values=("_raw_hcn", lambda x: " | ".join(sorted(set(x)))),
                        Count=("_norm_hcn", "nunique"),
                    )
                    .reset_index()
                )
                agg["System"] = system_name
                agg["Conflict_Type"] = "One Serial -> Multiple HCNs"
                agg = agg.rename(columns={"_norm_serial": "Identifier"})
                card_frames.append(agg[["System", "Conflict_Type", "Identifier", "Count", "Distinct_Values"]])

        # 5. Cardinality: 1 Serial -> Multiple Parcels
        if not valid_parcel.empty:
            s_to_p = valid_parcel.groupby("_norm_serial")["_norm_parcel"].nunique()
            multi_p_keys = s_to_p[s_to_p > 1].index
            if len(multi_p_keys) > 0:
                sub = valid_parcel[valid_parcel["_norm_serial"].isin(multi_p_keys)]
                agg = (
                    sub.groupby("_norm_serial")
                    .agg(
                        Distinct_Values=("_raw_parcel", lambda x: " | ".join(sorted(set(x)))),
                        Count=("_norm_parcel", "nunique"),
                    )
                    .reset_index()
                )
                agg["System"] = system_name
                agg["Conflict_Type"] = "One Serial -> Multiple Parcel IDs"
                agg = agg.rename(columns={"_norm_serial": "Identifier"})
                card_frames.append(agg[["System", "Conflict_Type", "Identifier", "Count", "Distinct_Values"]])

        # 6. Cardinality: 1 HCN -> Multiple Serials
        if not valid_hcn.empty:
            h_to_s = valid_hcn.groupby("_norm_hcn")["_norm_serial"].nunique()
            multi_s_keys = h_to_s[h_to_s > 1].index
            if len(multi_s_keys) > 0:
                sub = valid_hcn[valid_hcn["_norm_hcn"].isin(multi_s_keys)]
                agg = (
                    sub.groupby("_norm_hcn")
                    .agg(
                        Distinct_Values=("_raw_serial", lambda x: " | ".join(sorted(set(x)))),
                        Count=("_norm_serial", "nunique"),
                    )
                    .reset_index()
                )
                agg["System"] = system_name
                agg["Conflict_Type"] = "One HCN -> Multiple Serial Numbers"
                agg = agg.rename(columns={"_norm_hcn": "Identifier"})
                card_frames.append(agg[["System", "Conflict_Type", "Identifier", "Count", "Distinct_Values"]])

    dup_df = pd.concat(dup_frames, ignore_index=True) if dup_frames else pd.DataFrame()
    card_df = pd.concat(card_frames, ignore_index=True) if card_frames else pd.DataFrame()
    return dup_df, card_df


def _collect_data_quality_issues(
    std_df: pd.DataFrame,
    system_name: str,
    mapping: SystemMapping,
) -> pd.DataFrame:
    """Isolate blank Serial Numbers and missing HCN/Parcel attributes per system."""
    miss_s = std_df["_serial_missing"].astype(bool)
    miss_h = std_df["_hcn_missing"].astype(bool) if mapping.HCN else pd.Series(False, index=std_df.index)
    miss_p = std_df["_parcel_missing"].astype(bool) if mapping.Parcel_ID else pd.Series(False, index=std_df.index)

    any_dq = miss_s | miss_h | miss_p
    if not any_dq.any():
        return pd.DataFrame()

    sub = std_df.loc[any_dq]
    s_flags = miss_s.loc[sub.index]
    h_flags = miss_h.loc[sub.index]
    p_flags = miss_p.loc[sub.index]

    issue_labels: list[str] = []
    for idx in sub.index:
        parts: list[str] = []
        if s_flags.loc[idx]:
            parts.append("Missing / Blank Serial Number")
        if h_flags.loc[idx]:
            parts.append("Missing / Blank HCN")
        if p_flags.loc[idx]:
            parts.append("Missing / Blank Parcel ID")
        issue_labels.append("; ".join(parts))

    return pd.DataFrame(
        {
            "System": system_name,
            "Serial_Number": sub["_raw_serial"].to_numpy(),
            "HCN": sub["_raw_hcn"].to_numpy(),
            "Parcel_ID": sub["_raw_parcel"].to_numpy(),
            "Quality_Issue": issue_labels,
            "Source_File": sub["_source_file"].to_numpy(),
            "Source_Row": sub["_source_row"].to_numpy(),
        }
    )


def _collapse_for_outer_join(
    std_df: pd.DataFrame, system_name: str, extra_fields: list[str]
) -> pd.DataFrame:
    """Produce exactly 1 representative row per valid _norm_serial for safe outer join."""
    valid = std_df.loc[~std_df["_serial_missing"]].copy()
    if valid.empty:
        return pd.DataFrame(columns=["Norm_Serial"])

    dup_counts = valid.groupby("_norm_serial", sort=False).size().rename(f"{system_name}_Dup_Count")
    first_rows = valid.drop_duplicates(subset=["_norm_serial"], keep="first").set_index("_norm_serial")

    res = pd.DataFrame(index=first_rows.index)
    res.index.name = "Norm_Serial"
    res[f"In_{system_name}"] = True
    res[f"{system_name}_Serial"] = first_rows["_raw_serial"]
    res[f"{system_name}_Trim_Serial"] = first_rows["_trim_serial"]
    res[f"{system_name}_HCN"] = first_rows["_raw_hcn"]
    res[f"{system_name}_Trim_HCN"] = first_rows["_trim_hcn"]
    res[f"{system_name}_Norm_HCN"] = first_rows["_norm_hcn"]
    res[f"{system_name}_HCN_Missing"] = first_rows["_hcn_missing"]
    res[f"{system_name}_Parcel"] = first_rows["_raw_parcel"]
    res[f"{system_name}_Trim_Parcel"] = first_rows["_trim_parcel"]
    res[f"{system_name}_Norm_Parcel"] = first_rows["_norm_parcel"]
    res[f"{system_name}_Parcel_Missing"] = first_rows["_parcel_missing"]
    res[f"{system_name}_Group"] = first_rows["_group_val"]
    res[f"{system_name}_Source_File"] = first_rows["_source_file"]
    res[f"{system_name}_Source_Row"] = first_rows["_source_row"]
    res[f"{system_name}_X_UTM37N"] = first_rows["_x_utm37n"]
    res[f"{system_name}_Y_UTM37N"] = first_rows["_y_utm37n"]
    res[f"{system_name}_Lon"] = first_rows["_lon"]
    res[f"{system_name}_Lat"] = first_rows["_lat"]
    res[f"{system_name}_Dup_Count"] = dup_counts

    for extra in extra_fields:
        raw_col = f"_extra_raw__{extra}"
        norm_col = f"_extra_norm__{extra}"
        miss_col = f"_extra_miss__{extra}"
        if raw_col in first_rows.columns:
            res[f"{system_name}_Extra_{extra}_Raw"] = first_rows[raw_col]
            res[f"{system_name}_Extra_{extra}_Norm"] = first_rows[norm_col]
            res[f"{system_name}_Extra_{extra}_Miss"] = first_rows[miss_col]

    return res.reset_index()


def _compare_attribute_across_systems(
    master_df: pd.DataFrame,
    active_systems: list[str],
    mapped_systems: list[str],
    attr_prefix: str,  # "HCN" or "Parcel"
) -> pd.Series:
    """Vectorized cross-system attribute comparison returning detailed status."""
    n = len(master_df)
    if len(mapped_systems) < 2:
        return pd.Series(["Not Compared (Single Mapping)"] * n, index=master_df.index, dtype="object")

    status = pd.Series(["Single System Only"] * n, index=master_df.index, dtype="object")

    # Count how many systems in mapped_systems actually contain this meter
    present_in_mapped = np.zeros(n, dtype=int)
    non_missing_count = np.zeros(n, dtype=int)
    missing_attr_count = np.zeros(n, dtype=int)

    norm_cols: list[pd.Series] = []
    trim_cols: list[pd.Series] = []
    raw_cols: list[pd.Series] = []
    pres_cols: list[pd.Series] = []

    for sys_name in mapped_systems:
        in_sys = master_df[f"In_{sys_name}"].astype(bool)
        is_miss = master_df[f"{sys_name}_{attr_prefix}_Missing"].astype(bool)
        present_in_mapped += in_sys.to_numpy(dtype=int)
        non_missing_count += (in_sys & ~is_miss).to_numpy(dtype=int)
        missing_attr_count += (in_sys & is_miss).to_numpy(dtype=int)

        pres_cols.append(in_sys)
        norm_cols.append(master_df[f"{sys_name}_Norm_{attr_prefix}"].where(in_sys & ~is_miss, ""))
        trim_cols.append(master_df[f"{sys_name}_Trim_{attr_prefix}"].where(in_sys & ~is_miss, ""))
        raw_cols.append(master_df[f"{sys_name}_{attr_prefix}"].where(in_sys & ~is_miss, ""))

    # Stack for vectorized uniqueness check across columns
    norm_arr = np.column_stack([s.to_numpy(dtype=object) for s in norm_cols])
    trim_arr = np.column_stack([s.to_numpy(dtype=object) for s in trim_cols])
    raw_arr = np.column_stack([s.to_numpy(dtype=object) for s in raw_cols])

    def _row_has_conflict(arr: np.ndarray) -> np.ndarray:
        # True where >= 2 non-empty values exist in row and are not all identical
        out = np.zeros(arr.shape[0], dtype=bool)
        for i in range(arr.shape[0]):
            vals = {v for v in arr[i] if v != ""}
            if len(vals) > 1:
                out[i] = True
        return out

    # Fast vectorized check for 2 or 3 systems
    multi_present = present_in_mapped >= 2
    norm_conflict = _row_has_conflict(norm_arr)
    trim_conflict = _row_has_conflict(trim_arr)
    raw_conflict = _row_has_conflict(raw_arr)

    both_missing = multi_present & (non_missing_count == 0)
    partial_missing = multi_present & (non_missing_count >= 1) & (missing_attr_count >= 1)

    status.loc[multi_present & ~norm_conflict & ~trim_conflict & ~raw_conflict] = "Matched"
    status.loc[multi_present & ~norm_conflict & ~trim_conflict & raw_conflict] = "Whitespace Difference"
    status.loc[multi_present & ~norm_conflict & trim_conflict] = "Formatting Difference"
    status.loc[both_missing] = "Missing in All Present Systems"
    status.loc[partial_missing & ~norm_conflict] = "Missing Attribute"
    status.loc[multi_present & norm_conflict & ~partial_missing] = "Mismatch"
    status.loc[multi_present & norm_conflict & partial_missing] = "Mismatch & Missing Attribute"
    return status


def run_reconciliation(
    raw_dfs: dict[str, pd.DataFrame],
    mappings: dict[str, SystemMapping],
    norm_config: NormalizationConfig,
    spatial_config: SpatialConfig,
) -> ReconciliationResult:
    """Execute full 2-way or 3-way reconciliation across active systems."""
    active_systems = [s for s in CANONICAL_SYSTEMS if raw_dfs.get(s) is not None]
    if len(active_systems) < 2:
        raise ValueError("At least two active systems are required for reconciliation.")

    std_dfs: dict[str, pd.DataFrame] = {}
    dup_list: list[pd.DataFrame] = []
    card_list: list[pd.DataFrame] = []
    dq_list: list[pd.DataFrame] = []
    spatial_qc_list: list[pd.DataFrame] = []
    system_row_counts: dict[str, int] = {}

    for sys_name in active_systems:
        raw_df = raw_dfs[sys_name]
        mapping = mappings[sys_name]
        system_row_counts[sys_name] = int(len(raw_df))

        std_df = prepare_system_dataframe(raw_df, mapping, norm_config, sys_name)
        std_df = resolve_tabular_coordinates(
            raw_df, std_df, mapping, source_crs=spatial_config.crs
        )
        std_dfs[sys_name] = std_df

        d_df, c_df = _find_duplicates_and_cardinality(std_df, sys_name)
        if not d_df.empty:
            dup_list.append(d_df)
        if not c_df.empty:
            card_list.append(c_df)

        dq_df = _collect_data_quality_issues(std_df, sys_name, mapping)
        if not dq_df.empty:
            dq_list.append(dq_df)

        sp_df = audit_system_spatial(std_df, sys_name, spatial_config)
        if not sp_df.empty:
            spatial_qc_list.append(sp_df)

    # Full outer join on Norm_Serial across active systems
    common_extra_fields: list[str] = []
    extra_sets = [set(mappings[s].Additional_Fields) for s in active_systems]
    if extra_sets:
        common_extra_fields = sorted(set.intersection(*extra_sets)) if len(extra_sets) > 1 else []

    collapsed_frames = [
        _collapse_for_outer_join(std_dfs[s], s, common_extra_fields)
        for s in active_systems
    ]

    master_df = collapsed_frames[0]
    for nxt in collapsed_frames[1:]:
        master_df = pd.merge(master_df, nxt, on="Norm_Serial", how="outer")

    # Fill presence booleans & missing defaults cleanly
    for s in CANONICAL_SYSTEMS:
        col = f"In_{s}"
        if s in active_systems:
            master_df[col] = master_df[col].fillna(False).astype(bool)
            master_df[f"{s}_Dup_Count"] = master_df[f"{s}_Dup_Count"].fillna(0).astype(int)
            for txt_col in (
                f"{s}_Serial",
                f"{s}_Trim_Serial",
                f"{s}_HCN",
                f"{s}_Trim_HCN",
                f"{s}_Norm_HCN",
                f"{s}_Parcel",
                f"{s}_Trim_Parcel",
                f"{s}_Norm_Parcel",
                f"{s}_Group",
                f"{s}_Source_File",
            ):
                master_df[txt_col] = master_df[txt_col].fillna("").astype(str)
            master_df[f"{s}_HCN_Missing"] = master_df[f"{s}_HCN_Missing"].fillna(True).astype(bool)
            master_df[f"{s}_Parcel_Missing"] = master_df[f"{s}_Parcel_Missing"].fillna(True).astype(bool)
        else:
            master_df[col] = False

    # Unified display Serial_Number (prefer GIS -> WMS -> C2M raw)
    display_serial = pd.Series([""] * len(master_df), index=master_df.index, dtype="object")
    for s in active_systems:
        mask = (display_serial == "") & (master_df[f"{s}_Serial"] != "")
        display_serial.loc[mask] = master_df.loc[mask, f"{s}_Serial"]
    master_df.insert(0, "Serial_Number", display_serial)

    # Unified Zone/District/Group field (prefer GIS -> WMS -> C2M)
    group_val = pd.Series([""] * len(master_df), index=master_df.index, dtype="object")
    for s in active_systems:
        mask = (group_val == "") & (master_df[f"{s}_Group"] != "")
        group_val.loc[mask] = master_df.loc[mask, f"{s}_Group"]
    master_df["Zone_Group"] = group_val.replace("", "Unassigned")

    # Unified GIS-preferred coordinates for map rendering
    x_map = pd.Series(np.nan, index=master_df.index, dtype="float64")
    y_map = pd.Series(np.nan, index=master_df.index, dtype="float64")
    lon_map = pd.Series(np.nan, index=master_df.index, dtype="float64")
    lat_map = pd.Series(np.nan, index=master_df.index, dtype="float64")
    for s in active_systems:
        mx = pd.to_numeric(master_df[f"{s}_X_UTM37N"], errors="coerce")
        my = pd.to_numeric(master_df[f"{s}_Y_UTM37N"], errors="coerce")
        mlon = pd.to_numeric(master_df[f"{s}_Lon"], errors="coerce")
        mlat = pd.to_numeric(master_df[f"{s}_Lat"], errors="coerce")
        fill_xy = x_map.isna() & mx.notna() & my.notna()
        x_map.loc[fill_xy] = mx.loc[fill_xy]
        y_map.loc[fill_xy] = my.loc[fill_xy]
        fill_ll = lon_map.isna() & mlon.notna() & mlat.notna()
        lon_map.loc[fill_ll] = mlon.loc[fill_ll]
        lat_map.loc[fill_ll] = mlat.loc[fill_ll]

    master_df["X_UTM37N"] = x_map
    master_df["Y_UTM37N"] = y_map
    master_df["Longitude"] = lon_map
    master_df["Latitude"] = lat_map

    # Cross-system spatial distances
    systems_with_spatial = [
        s for s in active_systems if bool(std_dfs[s]["_has_spatial_data"].any())
    ]
    master_df, cross_spatial_ok = compute_cross_system_distances(
        master_df, systems_with_spatial, spatial_config
    )
    if cross_spatial_ok:
        spatial_note = (
            f"Cross-system spatial distance computed across {', '.join(systems_with_spatial)} "
            f"(Acceptable <= {spatial_config.acceptable_dist_m}m, Warning <= {spatial_config.warning_dist_m}m)."
        )
    elif len(systems_with_spatial) == 1:
        spatial_note = (
            f"Only {systems_with_spatial[0]} contains spatial coordinates; cross-system coordinate "
            "distance comparison was skipped. Single-system spatial QC checks were still executed."
        )
    else:
        spatial_note = "No spatial coordinates were provided or mapped in the uploaded datasets."

    # Presence Combo label
    def _build_presence_label(row_flags: list[pd.Series]) -> pd.Series:
        labels = []
        arr = np.column_stack([f.to_numpy(dtype=bool) for f in row_flags])
        n_act = len(active_systems)
        for i in range(arr.shape[0]):
            present = [active_systems[j] for j in range(n_act) if arr[i, j]]
            if len(present) == n_act:
                labels.append(f"All {n_act} Systems")
            elif len(present) == 1:
                labels.append(f"{present[0]} Only")
            else:
                labels.append(" + ".join(present) + " Only")
        return pd.Series(labels, index=master_df.index, dtype="object")

    master_df["Presence_Combo"] = _build_presence_label(
        [master_df[f"In_{s}"] for s in active_systems]
    )

    # Attribute comparisons
    hcn_mapped = [s for s in active_systems if mappings[s].HCN]
    parcel_mapped = [s for s in active_systems if mappings[s].Parcel_ID]
    master_df["HCN_Status"] = _compare_attribute_across_systems(
        master_df, active_systems, hcn_mapped, "HCN"
    )
    master_df["Parcel_Status"] = _compare_attribute_across_systems(
        master_df, active_systems, parcel_mapped, "Parcel"
    )

    # Spatial QC lookup per Norm_Serial
    spatial_qc_df = (
        pd.concat(spatial_qc_list, ignore_index=True)
        if spatial_qc_list
        else pd.DataFrame()
    )
    spatial_qc_by_serial: dict[str, list[str]] = {}
    if not spatial_qc_df.empty:
        valid_sp = spatial_qc_df[spatial_qc_df["Norm_Serial"] != ""]
        for norm_s, grp in valid_sp.groupby("Norm_Serial"):
            tags = [
                f"{r['System']}: {r['Spatial_Issue']}" for _, r in grp.iterrows()
            ]
            spatial_qc_by_serial[str(norm_s)] = tags

    # Build multi-label Issues_List & Overall_Status per unique meter
    n_rows = len(master_df)
    issues_lists: list[str] = []
    issue_counts: list[int] = []
    overall_statuses: list[str] = []

    norm_serials = master_df["Norm_Serial"].tolist()
    in_flags = {s: master_df[f"In_{s}"].tolist() for s in active_systems}
    dup_flags = {s: master_df[f"{s}_Dup_Count"].tolist() for s in active_systems}
    hcn_statuses = master_df["HCN_Status"].tolist()
    parcel_statuses = master_df["Parcel_Status"].tolist()
    coord_statuses = master_df["Coord_Diff_Status"].tolist()

    for i in range(n_rows):
        tags: list[str] = []
        missing_sys: list[str] = []
        for s in active_systems:
            if not in_flags[s][i]:
                missing_sys.append(s)
                tags.append(f"Missing in {s}")

        hs = hcn_statuses[i]
        ps = parcel_statuses[i]
        has_hcn_mismatch = "Mismatch" in hs
        has_parcel_mismatch = "Mismatch" in ps
        has_hcn_missing = "Missing" in hs and hs != "Single System Only"
        has_parcel_missing = "Missing" in ps and ps != "Single System Only"
        has_fmt_diff = ("Formatting" in hs) or ("Whitespace" in hs) or ("Formatting" in ps) or ("Whitespace" in ps)

        if has_hcn_mismatch:
            tags.append("HCN Mismatch")
        if has_parcel_mismatch:
            tags.append("Parcel ID Mismatch")
        if has_hcn_missing:
            tags.append("Missing HCN")
        if has_parcel_missing:
            tags.append("Missing Parcel ID")
        if ("Formatting" in hs) or ("Whitespace" in hs):
            tags.append(f"HCN {hs}")
        if ("Formatting" in ps) or ("Whitespace" in ps):
            tags.append(f"Parcel {ps}")

        has_dup = False
        for s in active_systems:
            if dup_flags[s][i] > 1:
                has_dup = True
                tags.append(f"Duplicate Serial in {s}")

        cs = coord_statuses[i]
        has_coord_issue = cs in {"Warning", "Requires Investigation"}
        if has_coord_issue:
            tags.append(f"Coordinate Discrepancy ({cs})")

        sp_tags = spatial_qc_by_serial.get(norm_serials[i], [])
        if sp_tags:
            has_coord_issue = True
            tags.extend(sp_tags)

        # Deduplicate while preserving order
        unique_tags = list(dict.fromkeys(tags))
        issues_lists.append("; ".join(unique_tags) if unique_tags else "None")
        issue_counts.append(len(unique_tags))

        # Intelligent Overall_Status classification
        if not unique_tags:
            overall_statuses.append("Fully Matched")
        else:
            # Count distinct high-level issue dimensions
            dimensions: list[str] = []
            if len(missing_sys) >= 2:
                dimensions.append("MissingMultiple")
            elif len(missing_sys) == 1:
                dimensions.append(f"Missing_{missing_sys[0]}")
            if has_hcn_mismatch:
                dimensions.append("HCN_Mismatch")
            if has_parcel_mismatch:
                dimensions.append("Parcel_Mismatch")
            if has_dup:
                dimensions.append("Duplicate")
            if has_coord_issue:
                dimensions.append("Spatial")
            if has_hcn_missing or has_parcel_missing:
                dimensions.append("MissingAttr")
            if has_fmt_diff and not (has_hcn_mismatch or has_parcel_mismatch):
                dimensions.append("Formatting")

            if len(dimensions) == 1:
                d0 = dimensions[0]
                if d0 == "MissingMultiple":
                    overall_statuses.append("Missing in Multiple Systems")
                elif d0.startswith("Missing_"):
                    overall_statuses.append(f"Missing in {d0.split('_')[1]}")
                elif d0 == "HCN_Mismatch":
                    overall_statuses.append("HCN Mismatch")
                elif d0 == "Parcel_Mismatch":
                    overall_statuses.append("Parcel ID Mismatch")
                elif d0 == "Duplicate":
                    overall_statuses.append("Duplicate Serial Number")
                elif d0 == "Spatial":
                    overall_statuses.append("Coordinate Discrepancy")
                elif d0 == "MissingAttr":
                    overall_statuses.append("Missing Attribute")
                elif d0 == "Formatting":
                    overall_statuses.append("Formatting Difference Only")
                else:
                    overall_statuses.append("Requires Review")
            elif set(dimensions) == {"HCN_Mismatch", "Parcel_Mismatch"}:
                overall_statuses.append("HCN and Parcel ID Mismatch")
            else:
                overall_statuses.append("Multiple Issues")

    master_df["Issues_List"] = issues_lists
    master_df["Issue_Count"] = issue_counts
    master_df["Overall_Status"] = overall_statuses

    # Combine spatial discrepancies (per-system QC + cross-system distance alerts)
    if cross_spatial_ok:
        dist_alerts = master_df[
            master_df["Coord_Diff_Status"].isin(["Warning", "Requires Investigation"])
        ]
        if not dist_alerts.empty:
            alert_rows = pd.DataFrame(
                {
                    "System": "Cross-System",
                    "Serial_Number": dist_alerts["Serial_Number"],
                    "Norm_Serial": dist_alerts["Norm_Serial"],
                    "X_UTM37N": dist_alerts["X_UTM37N"],
                    "Y_UTM37N": dist_alerts["Y_UTM37N"],
                    "Latitude": dist_alerts["Latitude"],
                    "Longitude": dist_alerts["Longitude"],
                    "Spatial_Issue": dist_alerts.apply(
                        lambda r: f"Cross-System Distance {r['Max_Coord_Diff_m']} m ({r['Coord_Diff_Status']})",
                        axis=1,
                    ),
                    "Source_File": "",
                    "Source_Row": np.nan,
                }
            )
            spatial_discrepancies_df = pd.concat(
                [spatial_qc_df, alert_rows], ignore_index=True
            )
        else:
            spatial_discrepancies_df = spatial_qc_df
    else:
        spatial_discrepancies_df = spatial_qc_df

    # Pairwise directed gap tables
    pairwise_gaps: dict[str, pd.DataFrame] = {}
    pair_defs = [
        ("GIS_Not_In_C2M", "GIS", "C2M"),
        ("C2M_Not_In_GIS", "C2M", "GIS"),
        ("GIS_Not_In_WMS", "GIS", "WMS"),
        ("WMS_Not_In_GIS", "WMS", "GIS"),
        ("WMS_Not_In_C2M", "WMS", "C2M"),
        ("C2M_Not_In_WMS", "C2M", "WMS"),
    ]
    for key, present_sys, absent_sys in pair_defs:
        if present_sys in active_systems and absent_sys in active_systems:
            mask = master_df[f"In_{present_sys}"] & (~master_df[f"In_{absent_sys}"])
            pairwise_gaps[key] = master_df.loc[mask].copy()

    hcn_mismatches = master_df[
        master_df["HCN_Status"].str.contains("Mismatch", na=False)
    ].copy()
    parcel_mismatches = master_df[
        master_df["Parcel_Status"].str.contains("Mismatch", na=False)
    ].copy()
    multiple_issues_df = master_df[master_df["Issue_Count"] >= 2].copy()

    duplicates_df = (
        pd.concat(dup_list, ignore_index=True) if dup_list else pd.DataFrame()
    )
    cardinality_conflicts_df = (
        pd.concat(card_list, ignore_index=True) if card_list else pd.DataFrame()
    )
    data_quality_df = (
        pd.concat(dq_list, ignore_index=True) if dq_list else pd.DataFrame()
    )

    # Breakdown tables for dashboard / Excel / PDF
    presence_breakdown = (
        master_df["Presence_Combo"]
        .value_counts()
        .rename_axis("Presence_Combination")
        .reset_index(name="Unique_Meters")
    )
    status_breakdown = (
        master_df["Overall_Status"]
        .value_counts()
        .rename_axis("Overall_Status")
        .reset_index(name="Unique_Meters")
    )

    # Issue occurrence counts (explicitly represents issue occurrences, not unique meters)
    exploded_issues = (
        master_df.loc[master_df["Issues_List"] != "None", "Issues_List"]
        .str.split("; ")
        .explode()
    )
    issue_breakdown = (
        exploded_issues.value_counts()
        .rename_axis("Issue_Type")
        .reset_index(name="Occurrences")
        if not exploded_issues.empty
        else pd.DataFrame(columns=["Issue_Type", "Occurrences"])
    )

    total_unique = int(len(master_df))
    fully_matched = int((master_df["Overall_Status"] == "Fully Matched").sum())
    requiring_review = int(total_unique - fully_matched)
    match_rate_pct = round((fully_matched / total_unique) * 100.0, 2) if total_unique > 0 else 0.0

    dup_serial_rows = (
        int((duplicates_df["Duplicate_Type"] == "Duplicate Serial Number").sum())
        if not duplicates_df.empty
        else 0
    )
    blank_serial_rows = (
        int(data_quality_df["Quality_Issue"].str.contains("Serial Number", na=False).sum())
        if not data_quality_df.empty
        else 0
    )

    kpis: dict[str, Any] = {
        "active_systems": active_systems,
        "total_gis_rows": system_row_counts.get("GIS", 0),
        "total_wms_rows": system_row_counts.get("WMS", 0),
        "total_c2m_rows": system_row_counts.get("C2M", 0),
        "total_unique_meters": total_unique,
        "fully_matched": fully_matched,
        "match_rate_pct": match_rate_pct,
        "requiring_review": requiring_review,
        "missing_in_gis": int((~master_df["In_GIS"]).sum()) if "GIS" in active_systems else 0,
        "missing_in_wms": int((~master_df["In_WMS"]).sum()) if "WMS" in active_systems else 0,
        "missing_in_c2m": int((~master_df["In_C2M"]).sum()) if "C2M" in active_systems else 0,
        "hcn_mismatches": int(len(hcn_mismatches)),
        "parcel_mismatches": int(len(parcel_mismatches)),
        "duplicate_serial_rows": dup_serial_rows,
        "blank_serial_rows": blank_serial_rows,
        "spatial_discrepancy_rows": int(len(spatial_discrepancies_df)),
        "multiple_issues_meters": int(len(multiple_issues_df)),
    }

    return ReconciliationResult(
        active_systems=active_systems,
        master_df=master_df,
        kpis=kpis,
        presence_breakdown=presence_breakdown,
        issue_breakdown=issue_breakdown,
        status_breakdown=status_breakdown,
        pairwise_gaps=pairwise_gaps,
        hcn_mismatches=hcn_mismatches,
        parcel_mismatches=parcel_mismatches,
        duplicates_df=duplicates_df,
        cardinality_conflicts_df=cardinality_conflicts_df,
        data_quality_df=data_quality_df,
        spatial_discrepancies_df=spatial_discrepancies_df,
        multiple_issues_df=multiple_issues_df,
        cross_system_spatial_possible=cross_spatial_ok,
        spatial_note=spatial_note,
        system_row_counts=system_row_counts,
    )
