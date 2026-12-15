"""Dynamic pivot table builder and preset management summaries."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.analyzer import ReconciliationResult

PIVOT_DIMENSIONS = [
    "Overall_Status",
    "Presence_Combo",
    "Match_Method",
    "Priority_Tier",
    "Lifecycle_Status",
    "Zone_Group",
    "Serial_Status",
    "HCN_Status",
    "Parcel_Status",
    "DMA_Status",
    "DMZ_Status",
    "Coord_Diff_Status",
    "In_GIS",
    "In_WMS",
    "In_C2M",
]

PIVOT_VALUE_FIELDS = [
    "Serial_Number",
    "Norm_Serial",
    "Issue_Count",
    "Max_Coord_Diff_m",
]

PIVOT_AGGFUNCS = ["count", "nunique", "sum", "mean"]


def build_pivot_table(
    df: pd.DataFrame,
    rows: list[str],
    columns: Optional[list[str]] = None,
    values: str = "Serial_Number",
    aggfunc: str = "count",
    add_totals: bool = True,
) -> pd.DataFrame:
    """Build a flattened, export-ready pivot table from master_df."""
    if df.empty or not rows:
        return pd.DataFrame()

    cols = [c for c in (columns or []) if c in df.columns and c not in rows]
    valid_rows = [r for r in rows if r in df.columns]
    if not valid_rows:
        return pd.DataFrame()

    val_col = values if values in df.columns else "Serial_Number"
    agg = aggfunc if aggfunc in PIVOT_AGGFUNCS else "count"
    if agg in {"sum", "mean"} and not pd.api.types.is_numeric_dtype(df[val_col]):
        agg = "count"

    work = df.copy()
    for d in valid_rows + cols:
        work[d] = work[d].astype(str)

    try:
        piv = pd.pivot_table(
            work,
            index=valid_rows,
            columns=cols if cols else None,
            values=val_col,
            aggfunc=agg,
            fill_value=0,
            margins=add_totals,
            margins_name="Total",
        )
    except Exception:
        return pd.DataFrame()

    if isinstance(piv, pd.Series):
        piv = piv.to_frame(name=f"{agg}_{val_col}")

    if isinstance(piv.columns, pd.MultiIndex):
        piv.columns = [
            " | ".join(str(x) for x in tup if str(x) != "")
            for tup in piv.columns.to_flat_index()
        ]
    else:
        piv.columns = [str(c) for c in piv.columns]

    piv = piv.reset_index()
    if agg == "mean":
        for c in piv.columns:
            if c not in valid_rows and pd.api.types.is_numeric_dtype(piv[c]):
                piv[c] = piv[c].round(2)
    return piv


def build_preset_pivots(result: ReconciliationResult) -> dict[str, pd.DataFrame]:
    """Generate executive summary pivot tables for dashboard & Excel export."""
    df = result.master_df
    presets: dict[str, pd.DataFrame] = {}

    if df.empty:
        return presets

    presets["Status_by_Presence"] = build_pivot_table(
        df,
        rows=["Overall_Status"],
        columns=["Presence_Combo"],
        values="Serial_Number",
        aggfunc="count",
    )
    presets["Status_by_Priority_Tier"] = build_pivot_table(
        df,
        rows=["Overall_Status"],
        columns=["Priority_Tier"],
        values="Serial_Number",
        aggfunc="count",
    )
    presets["HCN_vs_Parcel_Status"] = build_pivot_table(
        df,
        rows=["HCN_Status"],
        columns=["Parcel_Status"],
        values="Serial_Number",
        aggfunc="count",
    )
    if df["Zone_Group"].nunique() > 1 or (df["Zone_Group"] != "Unassigned").any():
        presets["Zone_by_Status"] = build_pivot_table(
            df,
            rows=["Zone_Group"],
            columns=["Overall_Status"],
            values="Serial_Number",
            aggfunc="count",
        )
    presets["Match_Method_Summary"] = build_pivot_table(
        df,
        rows=["Match_Method"],
        columns=["Overall_Status"],
        values="Serial_Number",
        aggfunc="count",
    )
    return presets
