"""Non-destructive ID normalization and system dataframe standardization."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.field_mapping import SystemMapping

PLACEHOLDER_STRINGS = {
    "",
    "nan",
    "none",
    "null",
    "n/a",
    "na",
    "nil",
    "<null>",
    "undefined",
    "-",
    "--",
    "---",
}


@dataclass
class NormalizationConfig:
    """User-configurable normalization options for matching & comparison."""

    trim_whitespace: bool = True
    case_insensitive: bool = True
    strip_leading_zeros: bool = True
    remove_dashes_spaces: bool = False


def normalize_id_series(
    series: pd.Series,
    config: NormalizationConfig,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return (raw, trimmed, normalized, is_missing) Series without mutating input.

    All operations are vectorized for high throughput (300k+ records).
    """
    raw = series.where(series.notna(), "").astype(str)
    # Collapse pandas string artifacts like 'None' / 'nan' only if literal NA-like
    trimmed = raw.str.strip()
    lower_trimmed = trimmed.str.lower()
    is_missing = lower_trimmed.isin(PLACEHOLDER_STRINGS)

    base = trimmed if config.trim_whitespace else raw.copy()
    norm = base.where(~is_missing, "")

    if config.remove_dashes_spaces:
        norm = norm.str.replace(r"[\s\-]+", "", regex=True)

    if config.case_insensitive:
        norm = norm.str.upper()

    if config.strip_leading_zeros:
        # Strip leading zeros while keeping at least one '0' if entire string is zeros
        norm = norm.str.replace(r"^0+(?=.)", "", regex=True)

    norm = norm.where(~is_missing, "")
    return raw, trimmed, norm, is_missing


def prepare_system_dataframe(
    df: pd.DataFrame,
    mapping: SystemMapping,
    config: NormalizationConfig,
    system_name: str,
) -> pd.DataFrame:
    """Standardize a raw ingested dataframe using the user's SystemMapping."""
    out = pd.DataFrame(index=df.index)
    n = len(df)

    # Serial Number (required)
    if mapping.Serial_Number and mapping.Serial_Number in df.columns:
        raw_s, trim_s, norm_s, miss_s = normalize_id_series(
            df[mapping.Serial_Number], config
        )
    else:
        empty = pd.Series([""] * n, index=df.index, dtype="object")
        raw_s, trim_s, norm_s, miss_s = (
            empty,
            empty,
            empty,
            pd.Series([True] * n, index=df.index, dtype="bool"),
        )

    out["_raw_serial"] = raw_s
    out["_trim_serial"] = trim_s
    out["_norm_serial"] = norm_s
    out["_serial_missing"] = miss_s

    # HCN (optional)
    if mapping.HCN and mapping.HCN in df.columns:
        raw_h, trim_h, norm_h, miss_h = normalize_id_series(df[mapping.HCN], config)
    else:
        empty = pd.Series([""] * n, index=df.index, dtype="object")
        raw_h, trim_h, norm_h, miss_h = (
            empty,
            empty,
            empty,
            pd.Series([True] * n, index=df.index, dtype="bool"),
        )

    out["_raw_hcn"] = raw_h
    out["_trim_hcn"] = trim_h
    out["_norm_hcn"] = norm_h
    out["_hcn_missing"] = miss_h

    # Parcel ID (optional)
    if mapping.Parcel_ID and mapping.Parcel_ID in df.columns:
        raw_p, trim_p, norm_p, miss_p = normalize_id_series(
            df[mapping.Parcel_ID], config
        )
    else:
        empty = pd.Series([""] * n, index=df.index, dtype="object")
        raw_p, trim_p, norm_p, miss_p = (
            empty,
            empty,
            empty,
            pd.Series([True] * n, index=df.index, dtype="bool"),
        )

    out["_raw_parcel"] = raw_p
    out["_trim_parcel"] = trim_p
    out["_norm_parcel"] = norm_p
    out["_parcel_missing"] = miss_p

    # Optional grouping field
    if mapping.Group_Field and mapping.Group_Field in df.columns:
        out["_group_val"] = df[mapping.Group_Field].fillna("").astype(str).str.strip()
    else:
        out["_group_val"] = ""

    # Optional additional comparison fields
    for extra in mapping.Additional_Fields:
        if extra in df.columns:
            _, _, norm_e, miss_e = normalize_id_series(df[extra], config)
            out[f"_extra_raw__{extra}"] = df[extra].fillna("").astype(str)
            out[f"_extra_norm__{extra}"] = norm_e
            out[f"_extra_miss__{extra}"] = miss_e

    # Traceability & spatial metadata columns
    out["_system"] = system_name
    out["_source_file"] = (
        df["_source_file"].astype(str) if "_source_file" in df.columns else system_name
    )
    out["_source_row"] = (
        df["_source_row"] if "_source_row" in df.columns else range(1, n + 1)
    )

    for spatial_col, default_val in [
        ("_has_geometry_col", False),
        ("_geom_missing", False),
        ("_geom_invalid", False),
        ("_x_raw", float("nan")),
        ("_y_raw", float("nan")),
        ("_x_utm37n", float("nan")),
        ("_y_utm37n", float("nan")),
        ("_lon", float("nan")),
        ("_lat", float("nan")),
        ("_source_crs", ""),
    ]:
        if spatial_col in df.columns:
            out[spatial_col] = df[spatial_col]
        else:
            out[spatial_col] = default_val

    return out
