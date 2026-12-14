"""Synthetic Madinah (EPSG:32637) dataset generator for Demo Mode and testing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.field_mapping import SystemMapping

MADINAH_DISTRICTS = [
    ("Al Haram", 561800.0, 2706600.0),
    ("Quba", 562400.0, 2703800.0),
    ("Al Awali", 565200.0, 2705100.0),
    ("Al Azhari", 558900.0, 2708300.0),
    ("Al Uyun", 560500.0, 2711200.0),
    ("King Fahd", 567300.0, 2708900.0),
]


def generate_sample_madinah_datasets(
    n_base: int = 300,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], dict[str, SystemMapping]]:
    """Generate realistic GIS, WMS, and C2M datasets with intentional reconciliation gaps.

    Includes:
    - Perfectly matched meters across GIS, WMS, C2M
    - Missing records in every direction (GIS-only, C2M-only, WMS-only, pairs)
    - Genuine HCN mismatches & Parcel ID mismatches
    - Formatting-only differences (leading zeros, lowercase, extra spaces)
    - Missing/null HCN & Parcel attributes
    - Blank/null Serial Numbers isolated for Data Quality
    - Duplicate Serial Numbers & duplicate HCNs
    - Spatial anomalies: (0,0), missing coordinates, out-of-Madinah coordinates, coincident points
    """
    rng = np.random.default_rng(seed)

    gis_rows: list[dict[str, object]] = []
    wms_rows: list[dict[str, object]] = []
    c2m_rows: list[dict[str, object]] = []

    for i in range(1, n_base + 1):
        district, cx, cy = MADINAH_DISTRICTS[i % len(MADINAH_DISTRICTS)]
        x = round(cx + float(rng.uniform(-900, 900)), 2)
        y = round(cy + float(rng.uniform(-900, 900)), 2)

        sn_num = 100000 + i
        serial_gis = f"WM-{sn_num}"
        serial_wms = f"WM-{sn_num}"
        serial_c2m = f"WM-{sn_num}"

        hcn_base = f"{200000 + i}"
        parcel_base = f"P-{50000 + i}"

        hcn_gis, hcn_wms, hcn_c2m = hcn_base, hcn_base, hcn_base
        p_gis, p_wms, p_c2m = parcel_base, parcel_base, parcel_base

        in_gis, in_wms, in_c2m = True, True, True

        # Deterministic scenario injection across buckets
        bucket = i % 25
        if bucket == 1:
            # Missing in C2M (GIS + WMS only)
            in_c2m = False
        elif bucket == 2:
            # Missing in WMS (GIS + C2M only)
            in_wms = False
        elif bucket == 3:
            # Missing in GIS (WMS + C2M only)
            in_gis = False
        elif bucket == 4:
            # GIS Only
            in_wms = False
            in_c2m = False
        elif bucket == 5:
            # C2M Only
            in_gis = False
            in_wms = False
        elif bucket == 6:
            # WMS Only
            in_gis = False
            in_c2m = False
        elif bucket == 7:
            # Genuine HCN Mismatch in C2M
            hcn_c2m = f"{900000 + i}"
        elif bucket == 8:
            # Genuine Parcel Mismatch in WMS & C2M
            p_wms = f"P-{80000 + i}"
            p_c2m = f"P-{85000 + i}"
        elif bucket == 9:
            # Both HCN and Parcel Mismatch
            hcn_c2m = f"{910000 + i}"
            p_c2m = f"P-{88000 + i}"
        elif bucket == 10:
            # Formatting-only difference (leading zeros & spaces & case)
            serial_c2m = f"  wm-{sn_num} "
            hcn_c2m = f"00{hcn_base}"
            p_wms = f"p-{50000 + i} "
        elif bucket == 11:
            # Missing attribute (HCN blank in C2M, Parcel blank in WMS)
            hcn_c2m = ""
            p_wms = ""
        elif bucket == 12:
            # Spatial anomaly: (0,0) in GIS
            x, y = 0.0, 0.0
        elif bucket == 13:
            # Spatial anomaly: Outside Madinah bounding box
            x, y = 250000.0, 2100000.0
        elif bucket == 14:
            # Spatial anomaly: Missing coordinates in GIS
            x, y = np.nan, np.nan
        elif bucket == 15:
            # Coincident coordinates with next meter
            x, y = 561800.0, 2706600.0
        elif bucket == 16 and i > 20:
            # Coincident partner
            x, y = 561800.0, 2706600.0

        if in_gis:
            gis_rows.append(
                {
                    "SERIAL_NO": serial_gis,
                    "HOUSE_CONN_NO": hcn_gis,
                    "PARCEL_ID": p_gis,
                    "DISTRICT": district,
                    "X_UTM37N": x,
                    "Y_UTM37N": y,
                }
            )
        if in_wms:
            wms_rows.append(
                {
                    "METER_SERIAL": serial_wms,
                    "CONNECTION_NO": hcn_wms,
                    "PARCEL_NUMBER": p_wms,
                    "DMA_ZONE": district,
                }
            )
        if in_c2m:
            c2m_rows.append(
                {
                    "METER_NUMBER": serial_c2m,
                    "HCN_CODE": hcn_c2m,
                    "PROPERTY_ID": p_c2m,
                    "AREA_NAME": district,
                }
            )

    # Inject duplicate serial numbers, duplicate HCNs, and blank serials
    if len(gis_rows) > 5:
        dup_gis = dict(gis_rows[0])
        dup_gis["HOUSE_CONN_NO"] = "299999"  # internal conflict
        gis_rows.append(dup_gis)
        gis_rows.append(
            {
                "SERIAL_NO": "",
                "HOUSE_CONN_NO": "299001",
                "PARCEL_ID": "P-59901",
                "DISTRICT": "Al Haram",
                "X_UTM37N": 561850.0,
                "Y_UTM37N": 2706650.0,
            }
        )

    if len(c2m_rows) > 5:
        c2m_rows.append(dict(c2m_rows[1]))
        c2m_rows.append(
            {
                "METER_NUMBER": "  ",
                "HCN_CODE": "299002",
                "PROPERTY_ID": "P-59902",
                "AREA_NAME": "Quba",
            }
        )

    if len(wms_rows) > 5:
        wms_rows.append(dict(wms_rows[2]))

    gis_df = pd.DataFrame(gis_rows)
    wms_df = pd.DataFrame(wms_rows)
    c2m_df = pd.DataFrame(c2m_rows)

    # Add spatial & traceability metadata columns matching loaders output
    for name, df in [("GIS", gis_df), ("WMS", wms_df), ("C2M", c2m_df)]:
        for col in df.columns:
            if col not in {"X_UTM37N", "Y_UTM37N"}:
                df[col] = df[col].fillna("").astype(str)
        df["_source_file"] = f"Sample_Madinah_{name}.csv"
        df["_source_row"] = range(1, len(df) + 1)
        df["_has_geometry_col"] = False
        df["_geom_missing"] = False
        df["_geom_invalid"] = False
        df["_x_raw"] = np.nan
        df["_y_raw"] = np.nan
        df["_x_utm37n"] = np.nan
        df["_y_utm37n"] = np.nan
        df["_lon"] = np.nan
        df["_lat"] = np.nan
        df["_source_crs"] = "EPSG:32637"

    mappings = {
        "GIS": SystemMapping(
            Serial_Number="SERIAL_NO",
            HCN="HOUSE_CONN_NO",
            Parcel_ID="PARCEL_ID",
            X_Coord="X_UTM37N",
            Y_Coord="Y_UTM37N",
            Group_Field="DISTRICT",
        ),
        "WMS": SystemMapping(
            Serial_Number="METER_SERIAL",
            HCN="CONNECTION_NO",
            Parcel_ID="PARCEL_NUMBER",
            Group_Field="DMA_ZONE",
        ),
        "C2M": SystemMapping(
            Serial_Number="METER_NUMBER",
            HCN="HCN_CODE",
            Parcel_ID="PROPERTY_ID",
            Group_Field="AREA_NAME",
        ),
    }

    return {"GIS": gis_df, "WMS": wms_df, "C2M": c2m_df}, mappings
