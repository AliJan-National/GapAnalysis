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
        norm = norm.str.replace(r"^0+(?=.)", "", regex=True)

    norm = norm.where(~is_missing, "")
    return raw, trimmed, norm, is_missing


def _attach_normalized_field(
    out: pd.DataFrame,
    df: pd.DataFrame,
    source_col: str | None,
    prefix: str,
    config: NormalizationConfig,
) -> None:
    n = len(df)
    if source_col and source_col in df.columns:
        raw_v, trim_v, norm_v, miss_v = normalize_id_series(df[source_col], config)
    else:
        empty = pd.Series([""] * n, index=df.index, dtype="object")
        raw_v, trim_v, norm_v = empty, empty, empty
        miss_v = pd.Series([True] * n, index=df.index, dtype="bool")

    out[f"_raw_{prefix}"] = raw_v
    out[f"_trim_{prefix}"] = trim_v
    out[f"_norm_{prefix}"] = norm_v
    out[f"_{prefix}_missing"] = miss_v


def prepare_system_dataframe(
    df: pd.DataFrame,
    mapping: SystemMapping,
    config: NormalizationConfig,
    system_name: str,
) -> pd.DataFrame:
    """Standardize a raw ingested dataframe using the user's SystemMapping."""
    out = pd.DataFrame(index=df.index)
    n = len(df)

    _attach_normalized_field(out, df, mapping.Serial_Number, "serial", config)
    _attach_normalized_field(out, df, mapping.HCN, "hcn", config)
    _attach_normalized_field(out, df, mapping.Parcel_ID, "parcel", config)
    _attach_normalized_field(out, df, mapping.Account_ID, "account", config)
    _attach_normalized_field(out, df, mapping.DMA, "dma", config)
    _attach_normalized_field(out, df, mapping.DMZ, "dmz", config)

    # Lifecycle status (Active / Inactive / Disconnected / etc.)
    if mapping.Lifecycle_Status and mapping.Lifecycle_Status in df.columns:
        lc_raw = df[mapping.Lifecycle_Status].fillna("").astype(str).str.strip()
        lc_missing = lc_raw.str.lower().isin(PLACEHOLDER_STRINGS)
        out["_lifecycle"] = lc_raw.where(~lc_missing, "")
    else:
        out["_lifecycle"] = ""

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
