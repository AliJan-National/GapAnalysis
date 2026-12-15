"""Spatial coordinate normalization, Madinah Province QC checks, and cross-system distance analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

from src.field_mapping import SystemMapping
from src.loaders import DEFAULT_CRS, WGS84_CRS


@dataclass
class SpatialConfig:
    """User-configurable spatial CRS, bounding box, and distance tolerances."""

    crs: str = DEFAULT_CRS
    # Madinah Province (Madinah City, Yanbu, Badr, Al Ula, Khaybar, Al Mahd) in EPSG:32637
    min_x: float = 310000.0
    max_x: float = 820000.0
    min_y: float = 2480000.0
    max_y: float = 3160000.0
    acceptable_dist_m: float = 1.0
    warning_dist_m: float = 5.0
    coincident_precision_decimals: int = 1  # 0.1m precision for coincident check


def resolve_tabular_coordinates(
    raw_df: pd.DataFrame,
    std_df: pd.DataFrame,
    mapping: SystemMapping,
    source_crs: str = DEFAULT_CRS,
) -> pd.DataFrame:
    """Populate _x_utm37n, _y_utm37n, _lon, _lat from mapped tabular columns if no geometry exists."""
    out = std_df.copy()
    has_geom = bool(out["_has_geometry_col"].any()) if "_has_geometry_col" in out else False
    if has_geom:
        out["_has_spatial_data"] = True
        out["_swapped_latlon"] = False
        return out

    has_xy = bool(
        mapping.X_Coord
        and mapping.Y_Coord
        and mapping.X_Coord in raw_df.columns
        and mapping.Y_Coord in raw_df.columns
    )
    has_latlon = bool(
        mapping.Latitude
        and mapping.Longitude
        and mapping.Latitude in raw_df.columns
        and mapping.Longitude in raw_df.columns
    )

    if not has_xy and not has_latlon:
        out["_has_spatial_data"] = False
        out["_swapped_latlon"] = False
        return out

    out["_has_spatial_data"] = True
    out["_swapped_latlon"] = False

    if has_xy:
        xs = pd.to_numeric(raw_df[mapping.X_Coord], errors="coerce").astype("float64")
        ys = pd.to_numeric(raw_df[mapping.Y_Coord], errors="coerce").astype("float64")
        out["_x_raw"] = xs.to_numpy()
        out["_y_raw"] = ys.to_numpy()

        valid_mask = xs.notna() & ys.notna() & ~((xs == 0.0) & (ys == 0.0))
        x_utm = xs.copy()
        y_utm = ys.copy()
        lon = pd.Series(np.nan, index=out.index, dtype="float64")
        lat = pd.Series(np.nan, index=out.index, dtype="float64")

        # Auto-detect if X/Y are actually geographic WGS84 degrees (e.g. X~39, Y~24)
        eff_crs = source_crs
        if valid_mask.any():
            med_x = float(xs.loc[valid_mask].abs().median())
            med_y = float(ys.loc[valid_mask].abs().median())
            if med_x <= 180.0 and med_y <= 90.0:
                eff_crs = WGS84_CRS

        if valid_mask.any():
            try:
                src_obj = CRS.from_user_input(eff_crs)
                utm_obj = CRS.from_user_input(DEFAULT_CRS)
                wgs_obj = CRS.from_user_input(WGS84_CRS)
                vx = xs.loc[valid_mask].to_numpy()
                vy = ys.loc[valid_mask].to_numpy()
                if src_obj != utm_obj:
                    t_utm = Transformer.from_crs(src_obj, utm_obj, always_xy=True)
                    ux, uy = t_utm.transform(vx, vy)
                    x_utm.loc[valid_mask] = ux
                    y_utm.loc[valid_mask] = uy
                t_wgs = Transformer.from_crs(utm_obj, wgs_obj, always_xy=True)
                lx, ly = t_wgs.transform(
                    x_utm.loc[valid_mask].to_numpy(),
                    y_utm.loc[valid_mask].to_numpy(),
                )
                lon.loc[valid_mask] = lx
                lat.loc[valid_mask] = ly
            except Exception:
                pass

        out["_x_utm37n"] = x_utm.to_numpy()
        out["_y_utm37n"] = y_utm.to_numpy()
        out["_lon"] = lon.to_numpy()
        out["_lat"] = lat.to_numpy()
        out["_geom_missing"] = (xs.isna() | ys.isna()).to_numpy()
        return out

    # Lat/Lon fallback
    lats = pd.to_numeric(raw_df[mapping.Latitude], errors="coerce").astype("float64")
    lons = pd.to_numeric(raw_df[mapping.Longitude], errors="coerce").astype("float64")
    out["_lat"] = lats.to_numpy()
    out["_lon"] = lons.to_numpy()
    out["_x_raw"] = lons.to_numpy()
    out["_y_raw"] = lats.to_numpy()

    # Detect swapped Lat/Lon (e.g. Saudi Lat in 34..50 and Lon in 15..32) or out-of-range degrees
    swapped_mask = (
        lats.notna()
        & lons.notna()
        & (
            (lats.abs() > 90.0)
            | ((lons >= 15.0) & (lons <= 32.0) & (lats >= 34.0) & (lats <= 50.0))
        )
    )
    out["_swapped_latlon"] = swapped_mask.to_numpy()

    valid_mask = (
        lats.notna()
        & lons.notna()
        & ~((lats == 0.0) & (lons == 0.0))
        & (lats.abs() <= 90.0)
        & (lons.abs() <= 180.0)
    )
    x_utm = pd.Series(np.nan, index=out.index, dtype="float64")
    y_utm = pd.Series(np.nan, index=out.index, dtype="float64")
    if valid_mask.any():
        try:
            t_utm = Transformer.from_crs(
                CRS.from_user_input(WGS84_CRS),
                CRS.from_user_input(DEFAULT_CRS),
                always_xy=True,
            )
            ux, uy = t_utm.transform(
                lons.loc[valid_mask].to_numpy(), lats.loc[valid_mask].to_numpy()
            )
            x_utm.loc[valid_mask] = ux
            y_utm.loc[valid_mask] = uy
        except Exception:
            pass
    out["_x_utm37n"] = x_utm.to_numpy()
    out["_y_utm37n"] = y_utm.to_numpy()
    out["_geom_missing"] = (lats.isna() | lons.isna()).to_numpy()
    return out


def audit_system_spatial(
    df: pd.DataFrame,
    system_name: str,
    config: SpatialConfig,
) -> pd.DataFrame:
    """Vectorized audit for missing geometry, (0,0), swapped Lat/Lon, out-of-bounds, and coincident meters."""
    has_spatial = bool(df["_has_spatial_data"].any()) if "_has_spatial_data" in df else False
    if not has_spatial:
        return pd.DataFrame()

    x = pd.to_numeric(df["_x_utm37n"], errors="coerce")
    y = pd.to_numeric(df["_y_utm37n"], errors="coerce")
    x_raw = pd.to_numeric(df["_x_raw"], errors="coerce")
    y_raw = pd.to_numeric(df["_y_raw"], errors="coerce")

    is_zero = (x_raw == 0.0) & (y_raw == 0.0)
    swapped = df["_swapped_latlon"].astype(bool) if "_swapped_latlon" in df else pd.Series(False, index=df.index)
    geom_missing = (df["_geom_missing"].astype(bool) | x.isna() | y.isna()) & (~is_zero) & (~swapped)
    geom_invalid = df["_geom_invalid"].astype(bool)
    non_finite = (~np.isfinite(x.fillna(0.0))) | (~np.isfinite(y.fillna(0.0)))

    valid_coords = (~geom_missing) & (~geom_invalid) & (~is_zero) & (~non_finite) & (~swapped) & x.notna() & y.notna()
    out_of_bounds = valid_coords & (
        (x < config.min_x)
        | (x > config.max_x)
        | (y < config.min_y)
        | (y > config.max_y)
    )

    coincident = pd.Series(False, index=df.index, dtype="bool")
    if valid_coords.any():
        rx = x.loc[valid_coords].round(config.coincident_precision_decimals)
        ry = y.loc[valid_coords].round(config.coincident_precision_decimals)
        coord_key = rx.astype(str) + "_" + ry.astype(str)
        coincident.loc[valid_coords] = coord_key.duplicated(keep=False)

    any_issue = geom_missing | geom_invalid | is_zero | non_finite | swapped | out_of_bounds | coincident
    if not any_issue.any():
        return pd.DataFrame()

    sub = df.loc[any_issue]
    # Pure vectorized string concatenation (zero Python loops!)
    s_tag = pd.Series("", index=sub.index, dtype="object")
    s_tag = s_tag + np.where(is_zero.loc[sub.index], "Zero Coordinates (0,0); ", "")
    s_tag = s_tag + np.where(swapped.loc[sub.index], "Swapped / Invalid Lat-Lon; ", "")
    s_tag = s_tag + np.where(geom_missing.loc[sub.index], "Missing Geometry / Coordinates; ", "")
    s_tag = s_tag + np.where(geom_invalid.loc[sub.index], "Invalid Geometry; ", "")
    s_tag = s_tag + np.where(non_finite.loc[sub.index], "Non-Finite Coordinates; ", "")
    s_tag = s_tag + np.where(out_of_bounds.loc[sub.index], "Outside Madinah Bounding Box; ", "")
    s_tag = s_tag + np.where(coincident.loc[sub.index], "Coincident / Duplicate Location; ", "")
    issues_col = s_tag.str.rstrip("; ")

    return pd.DataFrame(
        {
            "System": system_name,
            "Serial_Number": sub["_raw_serial"].to_numpy(),
            "Norm_Serial": sub["_norm_serial"].to_numpy(),
            "X_UTM37N": x.loc[sub.index].to_numpy(),
            "Y_UTM37N": y.loc[sub.index].to_numpy(),
            "Latitude": sub["_lat"].to_numpy(),
            "Longitude": sub["_lon"].to_numpy(),
            "Spatial_Issue": issues_col.to_numpy(),
            "Source_File": sub["_source_file"].to_numpy(),
            "Source_Row": sub["_source_row"].to_numpy(),
        }
    )


def compute_cross_system_distances(
    master_df: pd.DataFrame,
    systems_with_spatial: list[str],
    config: SpatialConfig,
) -> tuple[pd.DataFrame, bool]:
    """Compute pairwise Euclidean distances (meters in UTM37N) when 2+ systems have coordinates."""
    if len(systems_with_spatial) < 2:
        master_df["Max_Coord_Diff_m"] = np.nan
        master_df["Coord_Diff_Status"] = "Not Applicable (Single Spatial System)"
        return master_df, False

    pairs: list[tuple[str, str]] = []
    for i in range(len(systems_with_spatial)):
        for j in range(i + 1, len(systems_with_spatial)):
            pairs.append((systems_with_spatial[i], systems_with_spatial[j]))

    dist_cols: list[str] = []
    for s1, s2 in pairs:
        x1 = pd.to_numeric(master_df.get(f"{s1}_X_UTM37N"), errors="coerce")
        y1 = pd.to_numeric(master_df.get(f"{s1}_Y_UTM37N"), errors="coerce")
        x2 = pd.to_numeric(master_df.get(f"{s2}_X_UTM37N"), errors="coerce")
        y2 = pd.to_numeric(master_df.get(f"{s2}_Y_UTM37N"), errors="coerce")
        valid = (
            x1.notna()
            & y1.notna()
            & x2.notna()
            & y2.notna()
            & ~((x1 == 0.0) & (y1 == 0.0))
            & ~((x2 == 0.0) & (y2 == 0.0))
        )
        col_name = f"Dist_{s1}_{s2}_m"
        dist = pd.Series(np.nan, index=master_df.index, dtype="float64")
        dist.loc[valid] = np.hypot(x1.loc[valid] - x2.loc[valid], y1.loc[valid] - y2.loc[valid]).round(3)
        master_df[col_name] = dist
        dist_cols.append(col_name)

    max_diff = master_df[dist_cols].max(axis=1, skipna=True)
    master_df["Max_Coord_Diff_m"] = max_diff.round(3)

    status = pd.Series("Not Compared", index=master_df.index, dtype="object")
    has_dist = max_diff.notna()
    status.loc[has_dist & (max_diff <= config.acceptable_dist_m)] = "Acceptable"
    status.loc[
        has_dist
        & (max_diff > config.acceptable_dist_m)
        & (max_diff <= config.warning_dist_m)
    ] = "Warning"
    status.loc[has_dist & (max_diff > config.warning_dist_m)] = "Requires Investigation"
    master_df["Coord_Diff_Status"] = status
    return master_df, True
