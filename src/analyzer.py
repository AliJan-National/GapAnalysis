"""Core 2-way / 3-way Water Meter Reconciliation, Two-Pass Identity, Consensus & Audit Engine."""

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
class ReconciliationOptions:
    """Advanced matching & domain validation toggles."""

    enable_account_chain: bool = True
    enable_secondary_hcn_parcel_match: bool = True
    include_coord_distance_in_status: bool = True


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
    serial_mismatches: pd.DataFrame
    hcn_mismatches: pd.DataFrame
    parcel_mismatches: pd.DataFrame
    dma_dmz_mismatches: pd.DataFrame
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
                card_frames.append(
                    agg[["System", "Conflict_Type", "Identifier", "Count", "Distinct_Values"]]
                )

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
                card_frames.append(
                    agg[["System", "Conflict_Type", "Identifier", "Count", "Distinct_Values"]]
                )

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
                card_frames.append(
                    agg[["System", "Conflict_Type", "Identifier", "Count", "Distinct_Values"]]
                )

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
    s_flags = miss_s.loc[sub.index].to_numpy()
    h_flags = miss_h.loc[sub.index].to_numpy()
    p_flags = miss_p.loc[sub.index].to_numpy()

    issue_series = pd.Series("", index=sub.index, dtype="object")
    issue_series = issue_series + np.where(s_flags, "Missing / Blank Serial Number; ", "")
    issue_series = issue_series + np.where(h_flags, "Missing / Blank HCN; ", "")
    issue_series = issue_series + np.where(p_flags, "Missing / Blank Parcel ID; ", "")
    issue_labels = issue_series.str.rstrip("; ").to_numpy()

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
    res[f"{system_name}_Norm_Serial"] = first_rows.index.astype(str)
    res[f"{system_name}_HCN"] = first_rows["_raw_hcn"]
    res[f"{system_name}_Trim_HCN"] = first_rows["_trim_hcn"]
    res[f"{system_name}_Norm_HCN"] = first_rows["_norm_hcn"]
    res[f"{system_name}_HCN_Missing"] = first_rows["_hcn_missing"]
    res[f"{system_name}_Parcel"] = first_rows["_raw_parcel"]
    res[f"{system_name}_Trim_Parcel"] = first_rows["_trim_parcel"]
    res[f"{system_name}_Norm_Parcel"] = first_rows["_norm_parcel"]
    res[f"{system_name}_Parcel_Missing"] = first_rows["_parcel_missing"]
    res[f"{system_name}_Account"] = first_rows["_raw_account"]
    res[f"{system_name}_Norm_Account"] = first_rows["_norm_account"]
    res[f"{system_name}_Account_Missing"] = first_rows["_account_missing"]
    res[f"{system_name}_DMA"] = first_rows["_raw_dma"]
    res[f"{system_name}_Trim_DMA"] = first_rows["_trim_dma"]
    res[f"{system_name}_Norm_DMA"] = first_rows["_norm_dma"]
    res[f"{system_name}_DMA_Missing"] = first_rows["_dma_missing"]
    res[f"{system_name}_DMZ"] = first_rows["_raw_dmz"]
    res[f"{system_name}_Trim_DMZ"] = first_rows["_trim_dmz"]
    res[f"{system_name}_Norm_DMZ"] = first_rows["_norm_dmz"]
    res[f"{system_name}_DMZ_Missing"] = first_rows["_dmz_missing"]
    res[f"{system_name}_Lifecycle"] = first_rows["_lifecycle"]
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


def _system_column_list(sys_name: str, extra_fields: list[str]) -> list[str]:
    cols = [
        f"In_{sys_name}",
        f"{sys_name}_Serial",
        f"{sys_name}_Trim_Serial",
        f"{sys_name}_Norm_Serial",
        f"{sys_name}_HCN",
        f"{sys_name}_Trim_HCN",
        f"{sys_name}_Norm_HCN",
        f"{sys_name}_HCN_Missing",
        f"{sys_name}_Parcel",
        f"{sys_name}_Trim_Parcel",
        f"{sys_name}_Norm_Parcel",
        f"{sys_name}_Parcel_Missing",
        f"{sys_name}_Account",
        f"{sys_name}_Norm_Account",
        f"{sys_name}_Account_Missing",
        f"{sys_name}_DMA",
        f"{sys_name}_Trim_DMA",
        f"{sys_name}_Norm_DMA",
        f"{sys_name}_DMA_Missing",
        f"{sys_name}_DMZ",
        f"{sys_name}_Trim_DMZ",
        f"{sys_name}_Norm_DMZ",
        f"{sys_name}_DMZ_Missing",
        f"{sys_name}_Lifecycle",
        f"{sys_name}_Group",
        f"{sys_name}_Source_File",
        f"{sys_name}_Source_Row",
        f"{sys_name}_X_UTM37N",
        f"{sys_name}_Y_UTM37N",
        f"{sys_name}_Lon",
        f"{sys_name}_Lat",
        f"{sys_name}_Dup_Count",
    ]
    for extra in extra_fields:
        cols.extend(
            [
                f"{sys_name}_Extra_{extra}_Raw",
                f"{sys_name}_Extra_{extra}_Norm",
                f"{sys_name}_Extra_{extra}_Miss",
            ]
        )
    return cols


def _merge_unmatched_pairs(
    master_df: pd.DataFrame,
    left_mask: pd.Series,
    right_mask: pd.Series,
    key_series: pd.Series,
    active_systems: list[str],
    extra_fields: list[str],
    method_label: str,
) -> pd.DataFrame:
    """Safely merge 1-to-1 unique complementary rows on a fallback key without false merges."""
    left_df = master_df.loc[left_mask].copy()
    right_df = master_df.loc[right_mask].copy()
    if left_df.empty or right_df.empty:
        return master_df

    left_keys = key_series.loc[left_df.index]
    right_keys = key_series.loc[right_df.index]

    # Enforce strict 1-to-1 uniqueness on both sides
    l_counts = left_keys.value_counts()
    r_counts = right_keys.value_counts()
    unique_l = set(l_counts[l_counts == 1].index)
    unique_r = set(r_counts[r_counts == 1].index)
    common_keys = sorted(unique_l & unique_r - {""})
    if not common_keys:
        return master_df

    l_key_to_idx = {k: idx for idx, k in zip(left_df.index, left_keys) if k in common_keys}
    r_key_to_idx = {k: idx for idx, k in zip(right_df.index, right_keys) if k in common_keys}

    sys_cols_map = {
        s: [c for c in _system_column_list(s, extra_fields) if c in master_df.columns]
        for s in active_systems
    }

    # Bulk-evaluate overlap and transfer columns per system (100x faster than scalar .at loops)
    pair_l: list[Any] = []
    pair_r: list[Any] = []
    in_sys_vals = {s: master_df[f"In_{s}"].to_dict() for s in active_systems}
    for k in common_keys:
        li = l_key_to_idx[k]
        ri = r_key_to_idx[k]
        if any(in_sys_vals[s][li] and in_sys_vals[s][ri] for s in active_systems):
            continue
        pair_l.append(li)
        pair_r.append(ri)

    if not pair_l:
        return master_df

    for s in active_systems:
        s_li = [li for li, ri in zip(pair_l, pair_r) if in_sys_vals[s][ri] and not in_sys_vals[s][li]]
        s_ri = [ri for li, ri in zip(pair_l, pair_r) if in_sys_vals[s][ri] and not in_sys_vals[s][li]]
        if s_li:
            cols = sys_cols_map[s]
            master_df.loc[s_li, cols] = master_df.loc[s_ri, cols].to_numpy()

    master_df.loc[pair_l, "Match_Method"] = method_label
    master_df = master_df.drop(index=pair_r).reset_index(drop=True)
    return master_df


def _compare_attribute_across_systems(
    master_df: pd.DataFrame,
    mapped_systems: list[str],
    attr_prefix: str,  # "Serial", "HCN", "Parcel", "DMA", "DMZ"
) -> pd.Series:
    """Vectorized cross-system attribute comparison returning detailed status."""
    n = len(master_df)
    if len(mapped_systems) < 2:
        return pd.Series(
            ["Not Compared (Single Mapping)"] * n, index=master_df.index, dtype="object"
        )

    status = pd.Series(["Single System Only"] * n, index=master_df.index, dtype="object")
    present_in_mapped = np.zeros(n, dtype=int)
    non_missing_count = np.zeros(n, dtype=int)
    missing_attr_count = np.zeros(n, dtype=int)

    norm_cols: list[pd.Series] = []
    trim_cols: list[pd.Series] = []
    raw_cols: list[pd.Series] = []

    miss_col_suffix = f"_{attr_prefix}_Missing"
    for sys_name in mapped_systems:
        in_sys = master_df[f"In_{sys_name}"].astype(bool)
        if f"{sys_name}{miss_col_suffix}" in master_df.columns:
            is_miss = master_df[f"{sys_name}{miss_col_suffix}"].astype(bool)
        else:
            is_miss = master_df[f"{sys_name}_Norm_{attr_prefix}"].astype(str) == ""

        present_in_mapped += in_sys.to_numpy(dtype=int)
        non_missing_count += (in_sys & ~is_miss).to_numpy(dtype=int)
        missing_attr_count += (in_sys & is_miss).to_numpy(dtype=int)

        norm_cols.append(master_df[f"{sys_name}_Norm_{attr_prefix}"].where(in_sys & ~is_miss, ""))
        trim_cols.append(master_df[f"{sys_name}_Trim_{attr_prefix}"].where(in_sys & ~is_miss, ""))
        raw_cols.append(master_df[f"{sys_name}_{attr_prefix}"].where(in_sys & ~is_miss, ""))

    def _row_has_conflict(cols: list[pd.Series]) -> np.ndarray:
        arr = [c.to_numpy() for c in cols]
        k = len(arr)
        conflict = np.zeros(n, dtype=bool)
        for a in range(k):
            ca = arr[a]
            for b in range(a + 1, k):
                cb = arr[b]
                conflict |= (ca != "") & (cb != "") & (ca != cb)
        return conflict

    multi_present = present_in_mapped >= 2
    norm_conflict = _row_has_conflict(norm_cols)
    trim_conflict = _row_has_conflict(trim_cols)
    raw_conflict = _row_has_conflict(raw_cols)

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


def _compute_consensus_fixes(
    master_df: pd.DataFrame,
    mapped_systems: list[str],
    attr_prefix: str,
    status_col: str,
) -> pd.Series:
    """Compute 2-of-3 consensus or missing-fill remediation hints."""
    n = len(master_df)
    fixes = pd.Series([""] * n, index=master_df.index, dtype="object")
    if len(mapped_systems) < 2:
        return fixes

    needs_fix = master_df[status_col].str.contains("Mismatch|Missing Attribute", na=False)
    if not needs_fix.any():
        return fixes

    for idx in master_df.index[needs_fix]:
        present_vals: dict[str, tuple[str, str]] = {}
        missing_in: list[str] = []
        for s in mapped_systems:
            if not bool(master_df.at[idx, f"In_{s}"]):
                continue
            norm_v = str(master_df.at[idx, f"{s}_Norm_{attr_prefix}"])
            raw_v = str(master_df.at[idx, f"{s}_{attr_prefix}"])
            if norm_v == "":
                missing_in.append(s)
            else:
                present_vals[s] = (norm_v, raw_v)

        if not present_vals:
            continue

        # Count votes per normalized value
        votes: dict[str, list[tuple[str, str]]] = {}
        for s, (nv, rv) in present_vals.items():
            votes.setdefault(nv, []).append((s, rv))

        best_norm, supporters = max(votes.items(), key=lambda item: len(item[1]))
        best_raw = supporters[0][1]
        supporter_names = "+".join(s for s, _ in supporters)

        if len(supporters) >= 2:
            outliers = [s for s in present_vals if s not in {x[0] for x in supporters}] + missing_in
            if outliers:
                fixes.at[idx] = f"{best_raw} (Update {'/'.join(outliers)} — {supporter_names} agree)"
        elif len(present_vals) == 1 and missing_in:
            fixes.at[idx] = f"{best_raw} (Populate missing in {'/'.join(missing_in)})"
        else:
            conflict_desc = " vs ".join(f"{s}:{rv}" for s, (_, rv) in present_vals.items())
            fixes.at[idx] = f"Manual Review ({conflict_desc})"

    return fixes


def run_reconciliation(
    raw_dfs: dict[str, pd.DataFrame],
    mappings: dict[str, SystemMapping],
    norm_config: NormalizationConfig,
    spatial_config: SpatialConfig,
    options: ReconciliationOptions | None = None,
) -> ReconciliationResult:
    """Execute full 2-way or 3-way reconciliation with optional two-pass matching."""
    opts = options or ReconciliationOptions()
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

    extra_sets = [set(mappings[s].Additional_Fields) for s in active_systems]
    common_extra_fields = sorted(set.intersection(*extra_sets)) if len(extra_sets) > 1 else []

    collapsed_frames = [
        _collapse_for_outer_join(std_dfs[s], s, common_extra_fields)
        for s in active_systems
    ]

    # PASS 1: Full outer join on Norm_Serial
    master_df = collapsed_frames[0]
    for nxt in collapsed_frames[1:]:
        master_df = pd.merge(master_df, nxt, on="Norm_Serial", how="outer")

    # Fill presence & string defaults safely before Pass 2
    for s in CANONICAL_SYSTEMS:
        col = f"In_{s}"
        if s in active_systems:
            master_df[col] = master_df[col].fillna(False).astype(bool)
            master_df[f"{s}_Dup_Count"] = master_df[f"{s}_Dup_Count"].fillna(0).astype(int)
            for txt_col in (
                f"{s}_Serial",
                f"{s}_Trim_Serial",
                f"{s}_Norm_Serial",
                f"{s}_HCN",
                f"{s}_Trim_HCN",
                f"{s}_Norm_HCN",
                f"{s}_Parcel",
                f"{s}_Trim_Parcel",
                f"{s}_Norm_Parcel",
                f"{s}_Account",
                f"{s}_Norm_Account",
                f"{s}_DMA",
                f"{s}_Trim_DMA",
                f"{s}_Norm_DMA",
                f"{s}_DMZ",
                f"{s}_Trim_DMZ",
                f"{s}_Norm_DMZ",
                f"{s}_Lifecycle",
                f"{s}_Group",
                f"{s}_Source_File",
            ):
                master_df[txt_col] = master_df[txt_col].fillna("").astype(str)
            for bool_col in (
                f"{s}_HCN_Missing",
                f"{s}_Parcel_Missing",
                f"{s}_Account_Missing",
                f"{s}_DMA_Missing",
                f"{s}_DMZ_Missing",
            ):
                master_df[bool_col] = master_df[bool_col].fillna(True).astype(bool)
        else:
            master_df[col] = False

    present_count_p1 = sum(master_df[f"In_{s}"].astype(int) for s in active_systems)
    master_df["Match_Method"] = np.where(
        present_count_p1 >= 2, "Serial Number", "Single System Only"
    )

    # PASS 2A: Account_ID Chain for WMS <-> C2M (when both map Account_ID)
    if (
        opts.enable_account_chain
        and "WMS" in active_systems
        and "C2M" in active_systems
        and mappings["WMS"].Account_ID
        and mappings["C2M"].Account_ID
    ):
        left_c2m = master_df["In_C2M"] & (~master_df["In_WMS"])
        right_wms_only = master_df["In_WMS"] & (~master_df["In_C2M"]) & (
            ~master_df["In_GIS"] if "GIS" in active_systems else True
        )
        acct_key = pd.Series([""] * len(master_df), index=master_df.index, dtype="object")
        acct_key.loc[left_c2m] = master_df.loc[left_c2m, "C2M_Norm_Account"]
        acct_key.loc[right_wms_only] = master_df.loc[right_wms_only, "WMS_Norm_Account"]
        master_df = _merge_unmatched_pairs(
            master_df,
            left_c2m,
            right_wms_only,
            acct_key,
            active_systems,
            common_extra_fields,
            method_label="Account_ID Chain",
        )

    # PASS 2B: Secondary HCN + Parcel_ID Fallback (Meter Replacement / SERIAL_MISMATCH_ONLY)
    if opts.enable_secondary_hcn_parcel_match:
        # Pair anchor systems cleanly (GIS <-> C2M, then remaining GIS <-> WMS or WMS <-> C2M)
        pair_order = [("GIS", "C2M"), ("GIS", "WMS"), ("WMS", "C2M")]
        for s_left, s_right in pair_order:
            if s_left not in active_systems or s_right not in active_systems:
                continue
            if not (mappings[s_left].HCN and mappings[s_left].Parcel_ID and mappings[s_right].HCN and mappings[s_right].Parcel_ID):
                continue

            l_mask = master_df[f"In_{s_left}"] & (~master_df[f"In_{s_right}"])
            r_mask = master_df[f"In_{s_right}"] & (~master_df[f"In_{s_left}"])

            hp_key = pd.Series([""] * len(master_df), index=master_df.index, dtype="object")
            for m, src in ((l_mask, s_left), (r_mask, s_right)):
                valid_hp = m & (~master_df[f"{src}_HCN_Missing"]) & (~master_df[f"{src}_Parcel_Missing"])
                hp_key.loc[valid_hp] = (
                    master_df.loc[valid_hp, f"{src}_Norm_HCN"]
                    + "||"
                    + master_df.loc[valid_hp, f"{src}_Norm_Parcel"]
                )

            master_df = _merge_unmatched_pairs(
                master_df,
                l_mask,
                r_mask,
                hp_key,
                active_systems,
                common_extra_fields,
                method_label="HCN + Parcel Fallback",
            )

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

    # Unified Lifecycle Status (prefer C2M -> GIS -> WMS)
    lc_val = pd.Series([""] * len(master_df), index=master_df.index, dtype="object")
    for s in [x for x in ("C2M", "GIS", "WMS") if x in active_systems]:
        mask = (lc_val == "") & (master_df[f"{s}_Lifecycle"] != "")
        lc_val.loc[mask] = master_df.loc[mask, f"{s}_Lifecycle"]
    master_df["Lifecycle_Status"] = lc_val.replace("", "Unknown")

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

    # Vectorized Presence Combo label (using bitmask lookup)
    def _build_presence_label(row_flags: list[pd.Series]) -> pd.Series:
        n_act = len(active_systems)
        bit_val = np.zeros(len(master_df), dtype=int)
        for j, flag_s in enumerate(row_flags):
            bit_val += flag_s.to_numpy(dtype=int) * (1 << j)
        label_map: dict[int, str] = {}
        for mask_int in range(1, 1 << n_act):
            present = [active_systems[j] for j in range(n_act) if (mask_int & (1 << j))]
            if len(present) == n_act:
                label_map[mask_int] = f"All {n_act} Systems"
            elif len(present) == 1:
                label_map[mask_int] = f"{present[0]} Only"
            else:
                label_map[mask_int] = " + ".join(present) + " Only"
        return pd.Series(bit_val, index=master_df.index).map(label_map).fillna("None")

    master_df["Presence_Combo"] = _build_presence_label(
        [master_df[f"In_{s}"] for s in active_systems]
    )

    # Attribute comparisons
    serial_mapped = [s for s in active_systems if mappings[s].Serial_Number]
    hcn_mapped = [s for s in active_systems if mappings[s].HCN]
    parcel_mapped = [s for s in active_systems if mappings[s].Parcel_ID]
    dma_mapped = [s for s in active_systems if mappings[s].DMA]
    dmz_mapped = [s for s in active_systems if mappings[s].DMZ]

    master_df["Serial_Status"] = _compare_attribute_across_systems(
        master_df, serial_mapped, "Serial"
    )
    master_df["HCN_Status"] = _compare_attribute_across_systems(
        master_df, hcn_mapped, "HCN"
    )
    master_df["Parcel_Status"] = _compare_attribute_across_systems(
        master_df, parcel_mapped, "Parcel"
    )
    master_df["DMA_Status"] = _compare_attribute_across_systems(
        master_df, dma_mapped, "DMA"
    )
    master_df["DMZ_Status"] = _compare_attribute_across_systems(
        master_df, dmz_mapped, "DMZ"
    )

    # 2-of-3 Majority Consensus Suggested Fixes
    master_df["Suggested_HCN_Fix"] = _compute_consensus_fixes(
        master_df, hcn_mapped, "HCN", "HCN_Status"
    )
    master_df["Suggested_Parcel_Fix"] = _compute_consensus_fixes(
        master_df, parcel_mapped, "Parcel", "Parcel_Status"
    )
    master_df["Suggested_DMA_Fix"] = _compute_consensus_fixes(
        master_df, dma_mapped, "DMA", "DMA_Status"
    )

    # Spatial QC lookup per Norm_Serial
    spatial_qc_df = (
        pd.concat(spatial_qc_list, ignore_index=True)
        if spatial_qc_list
        else pd.DataFrame()
    )
    spatial_qc_by_serial: dict[str, list[str]] = {}
    if not spatial_qc_df.empty:
        valid_sp = spatial_qc_df.loc[spatial_qc_df["Norm_Serial"] != "", ["Norm_Serial", "System", "Spatial_Issue"]].copy()
        if not valid_sp.empty:
            valid_sp["Tagged"] = valid_sp["System"].astype(str) + ": " + valid_sp["Spatial_Issue"].astype(str)
            for ns_val, tag_val in zip(valid_sp["Norm_Serial"].tolist(), valid_sp["Tagged"].tolist()):
                spatial_qc_by_serial.setdefault(str(ns_val), []).append(tag_val)

    # Build multi-label Issues_List & Overall_Status per unique meter
    n_rows = len(master_df)
    issues_lists: list[str] = []
    issue_counts: list[int] = []
    overall_statuses: list[str] = []

    norm_serials = master_df["Norm_Serial"].tolist()
    in_flags = {s: master_df[f"In_{s}"].tolist() for s in active_systems}
    dup_flags = {s: master_df[f"{s}_Dup_Count"].tolist() for s in active_systems}
    serial_statuses = master_df["Serial_Status"].tolist()
    hcn_statuses = master_df["HCN_Status"].tolist()
    parcel_statuses = master_df["Parcel_Status"].tolist()
    dma_statuses = master_df["DMA_Status"].tolist()
    dmz_statuses = master_df["DMZ_Status"].tolist()
    coord_statuses = master_df["Coord_Diff_Status"].tolist()
    match_methods = master_df["Match_Method"].tolist()

    for i in range(n_rows):
        tags: list[str] = []
        missing_sys: list[str] = []
        for s in active_systems:
            if not in_flags[s][i]:
                missing_sys.append(s)
                tags.append(f"Missing in {s}")

        ss = serial_statuses[i]
        hs = hcn_statuses[i]
        ps = parcel_statuses[i]
        ds = dma_statuses[i]
        zs = dmz_statuses[i]

        has_serial_mismatch = "Mismatch" in ss
        has_hcn_mismatch = "Mismatch" in hs
        has_parcel_mismatch = "Mismatch" in ps
        has_dma_mismatch = "Mismatch" in ds
        has_dmz_mismatch = "Mismatch" in zs

        has_hcn_missing = "Missing" in hs and hs != "Single System Only"
        has_parcel_missing = "Missing" in ps and ps != "Single System Only"
        has_fmt_diff = (
            ("Formatting" in ss)
            or ("Whitespace" in ss)
            or ("Formatting" in hs)
            or ("Whitespace" in hs)
            or ("Formatting" in ps)
            or ("Whitespace" in ps)
        )

        if has_serial_mismatch:
            tags.append(f"Serial Number Mismatch ({match_methods[i]})")
        if has_hcn_mismatch:
            tags.append("HCN Mismatch")
        if has_parcel_mismatch:
            tags.append("Parcel ID Mismatch")
        if has_dma_mismatch:
            tags.append("DMA Mismatch")
        if has_dmz_mismatch:
            tags.append("DMZ Mismatch")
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
        has_coord_alert = cs in {"Warning", "Requires Investigation"}
        if has_coord_alert and opts.include_coord_distance_in_status:
            tags.append(f"Coordinate Discrepancy ({cs})")
        has_coord_issue = has_coord_alert and opts.include_coord_distance_in_status

        sp_tags = spatial_qc_by_serial.get(norm_serials[i], [])
        if sp_tags:
            has_coord_issue = True
            tags.extend(sp_tags)

        unique_tags = list(dict.fromkeys(tags))
        issues_lists.append("; ".join(unique_tags) if unique_tags else "None")
        issue_counts.append(len(unique_tags))

        if not unique_tags:
            overall_statuses.append("Fully Matched")
        else:
            dimensions: list[str] = []
            if len(missing_sys) >= 2:
                dimensions.append("MissingMultiple")
            elif len(missing_sys) == 1:
                dimensions.append(f"Missing_{missing_sys[0]}")
            if has_serial_mismatch:
                dimensions.append("Serial_Mismatch")
            if has_hcn_mismatch:
                dimensions.append("HCN_Mismatch")
            if has_parcel_mismatch:
                dimensions.append("Parcel_Mismatch")
            if has_dma_mismatch or has_dmz_mismatch:
                dimensions.append("DMA_DMZ_Mismatch")
            if has_dup:
                dimensions.append("Duplicate")
            if has_coord_issue:
                dimensions.append("Spatial")
            if has_hcn_missing or has_parcel_missing:
                dimensions.append("MissingAttr")
            if has_fmt_diff and not (has_serial_mismatch or has_hcn_mismatch or has_parcel_mismatch):
                dimensions.append("Formatting")

            if len(dimensions) == 1:
                d0 = dimensions[0]
                if d0 == "MissingMultiple":
                    overall_statuses.append("Missing in Multiple Systems")
                elif d0.startswith("Missing_"):
                    overall_statuses.append(f"Missing in {d0.split('_')[1]}")
                elif d0 == "Serial_Mismatch":
                    overall_statuses.append("Serial Mismatch Only (Meter Replacement)")
                elif d0 == "HCN_Mismatch":
                    overall_statuses.append("HCN Mismatch")
                elif d0 == "Parcel_Mismatch":
                    overall_statuses.append("Parcel ID Mismatch")
                elif d0 == "DMA_DMZ_Mismatch":
                    overall_statuses.append("DMA / DMZ Mismatch")
                elif d0 == "Duplicate":
                    if not missing_sys and not has_serial_mismatch and not has_hcn_mismatch and not has_parcel_mismatch:
                        overall_statuses.append("Contested Full Match (Duplicate in Source)")
                    else:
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

    # Lifecycle Priority Tier
    priority_tiers: list[str] = []
    lc_list = master_df["Lifecycle_Status"].tolist()
    for i, st_val in enumerate(overall_statuses):
        if st_val == "Fully Matched":
            priority_tiers.append("Matched")
        else:
            lc_low = lc_list[i].lower()
            if "active" in lc_low and "in" not in lc_low:
                priority_tiers.append("High (Active Meter)")
            elif lc_low not in ("", "unknown"):
                priority_tiers.append("Low (Inactive / Other)")
            else:
                priority_tiers.append("Standard")
    master_df["Priority_Tier"] = priority_tiers

    # Spatial discrepancy consolidation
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
                    "Spatial_Issue": (
                        "Cross-System Distance "
                        + dist_alerts["Max_Coord_Diff_m"].astype(str)
                        + " m ("
                        + dist_alerts["Coord_Diff_Status"].astype(str)
                        + ")"
                    ).to_numpy(),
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

    serial_mismatches = master_df[
        master_df["Serial_Status"].str.contains("Mismatch", na=False)
    ].copy()
    hcn_mismatches = master_df[
        master_df["HCN_Status"].str.contains("Mismatch", na=False)
    ].copy()
    parcel_mismatches = master_df[
        master_df["Parcel_Status"].str.contains("Mismatch", na=False)
    ].copy()
    dma_dmz_mismatches = master_df[
        master_df["DMA_Status"].str.contains("Mismatch", na=False)
        | master_df["DMZ_Status"].str.contains("Mismatch", na=False)
    ].copy()
    multiple_issues_df = master_df[master_df["Issue_Count"] >= 2].copy()

    duplicates_df = pd.concat(dup_list, ignore_index=True) if dup_list else pd.DataFrame()
    cardinality_conflicts_df = pd.concat(card_list, ignore_index=True) if card_list else pd.DataFrame()
    data_quality_df = pd.concat(dq_list, ignore_index=True) if dq_list else pd.DataFrame()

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

    from collections import Counter

    issue_counter: Counter[str] = Counter()
    for il in issues_lists:
        if il != "None":
            issue_counter.update(il.split("; "))
    if issue_counter:
        issue_breakdown = pd.DataFrame(
            issue_counter.most_common(), columns=["Issue_Type", "Occurrences"]
        )
    else:
        issue_breakdown = pd.DataFrame(columns=["Issue_Type", "Occurrences"])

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
        "serial_mismatches": int(len(serial_mismatches)),
        "hcn_mismatches": int(len(hcn_mismatches)),
        "parcel_mismatches": int(len(parcel_mismatches)),
        "dma_dmz_mismatches": int(len(dma_dmz_mismatches)),
        "contested_full_matches": int(
            (master_df["Overall_Status"] == "Contested Full Match (Duplicate in Source)").sum()
        ),
        "secondary_matched_count": int(
            master_df["Match_Method"].isin(["HCN + Parcel Fallback", "Account_ID Chain"]).sum()
        ),
        "high_priority_active_gaps": int(
            (master_df["Priority_Tier"] == "High (Active Meter)").sum()
        ),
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
        serial_mismatches=serial_mismatches,
        hcn_mismatches=hcn_mismatches,
        parcel_mismatches=parcel_mismatches,
        dma_dmz_mismatches=dma_dmz_mismatches,
        duplicates_df=duplicates_df,
        cardinality_conflicts_df=cardinality_conflicts_df,
        data_quality_df=data_quality_df,
        spatial_discrepancies_df=spatial_discrepancies_df,
        multiple_issues_df=multiple_issues_df,
        cross_system_spatial_possible=cross_spatial_ok,
        spatial_note=spatial_note,
        system_row_counts=system_row_counts,
    )
