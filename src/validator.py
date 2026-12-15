"""Pre-reconciliation schema, mapping, and data quality validation."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.field_mapping import SystemMapping


@dataclass
class ValidationReport:
    """Result of pre-reconciliation validation across active systems."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    system_summaries: dict[str, dict[str, int]] = field(default_factory=dict)


def validate_inputs(
    raw_dfs: dict[str, pd.DataFrame],
    mappings: dict[str, SystemMapping],
) -> ValidationReport:
    """Validate uploaded DataFrames and user field mappings before reconciliation."""
    errors: list[str] = []
    warnings: list[str] = []
    summaries: dict[str, dict[str, int]] = {}

    active_systems = [name for name, df in raw_dfs.items() if df is not None]
    if len(active_systems) < 2:
        errors.append(
            "At least two systems (e.g., GIS and C2M, or GIS, C2M, and WMS) must be loaded to run reconciliation."
        )
        return ValidationReport(is_valid=False, errors=errors, warnings=warnings)

    for sys_name in active_systems:
        df = raw_dfs[sys_name]
        if df.empty:
            errors.append(f"{sys_name} dataset is empty (0 rows).")
            continue

        mapping = mappings.get(sys_name)
        if mapping is None or not mapping.Serial_Number:
            errors.append(
                f"{sys_name}: 'Serial_Number' column mapping is required before running reconciliation."
            )
            continue

        if mapping.Serial_Number not in df.columns:
            errors.append(
                f"{sys_name}: Mapped Serial_Number column '{mapping.Serial_Number}' was not found in the dataset."
            )
            continue

        # Warn on optional missing column references or partial coordinate pairs
        for opt_label in (
            "HCN",
            "Parcel_ID",
            "Account_ID",
            "DMA",
            "DMZ",
            "Lifecycle_Status",
            "Group_Field",
        ):
            col = getattr(mapping, opt_label)
            if col and col not in df.columns:
                warnings.append(
                    f"{sys_name}: Mapped {opt_label} column '{col}' is missing and will be ignored."
                )

        if bool(mapping.X_Coord) ^ bool(mapping.Y_Coord):
            warnings.append(
                f"{sys_name}: Both X_Coord and Y_Coord must be mapped together for UTM coordinate validation."
            )
        if bool(mapping.Latitude) ^ bool(mapping.Longitude):
            warnings.append(
                f"{sys_name}: Both Latitude and Longitude must be mapped together for WGS84 validation."
            )

        # Warn if same column mapped to multiple primary ID fields
        core_mapped = [
            c
            for c in (mapping.Serial_Number, mapping.HCN, mapping.Parcel_ID)
            if c is not None
        ]
        if len(core_mapped) != len(set(core_mapped)):
            warnings.append(
                f"{sys_name}: The same source column is mapped to multiple core identifier fields."
            )

        serial_series = df[mapping.Serial_Number].fillna("").astype(str).str.strip()
        blank_serials = int((serial_series == "").sum())
        if blank_serials > 0:
            warnings.append(
                f"{sys_name}: Found {blank_serials:,} row(s) with blank Serial_Number; "
                "these will be isolated in Data Quality Issues rather than discarded."
            )

        summaries[sys_name] = {
            "total_rows": int(len(df)),
            "blank_serials": blank_serials,
            "columns": int(len([c for c in df.columns if not c.startswith("_")])),
        }

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        system_summaries=summaries,
    )
