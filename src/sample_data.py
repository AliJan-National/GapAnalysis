"""Synthetic Madinah (EPSG:32637) dataset generator for Demo Mode and testing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.field_mapping import SystemMapping

MADINAH_DISTRICTS = [
    ("Al Haram", "HAR-01", "HRZ", 561800.0, 2706600.0),
    ("Quba", "QUB-02", "QBZ", 562400.0, 2703800.0),
    ("Al Awali", "AWA-01", "AWZ", 565200.0, 2705100.0),
    ("Al Azhari", "AZH-03", "AZZ", 558900.0, 2708300.0),
    ("Al Uyun", "UYU-01", "UYZ", 560500.0, 2711200.0),
    ("King Fahd", "FAH-01", "EAZ", 567300.0, 2708900.0),
]


def generate_sample_madinah_datasets(
    n_base: int = 300,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], dict[str, SystemMapping]]:
    """Generate realistic GIS, WMS, and C2M datasets with intentional reconciliation gaps."""
    rng = np.random.default_rng(seed)

    gis_rows: list[dict[str, object]] = []
    wms_rows: list[dict[str, object]] = []
    c2m_rows: list[dict[str, object]] = []

    for i in range(1, n_base + 1):
        district, dma, dmz, cx, cy = MADINAH_DISTRICTS[i % len(MADINAH_DISTRICTS)]
        x = round(cx + float(rng.uniform(-900, 900)), 2)
        y = round(cy + float(rng.uniform(-900, 900)), 2)

        sn_num = 100000 + i
        serial_gis = f"WM-{sn_num}"
        serial_wms = f"WM-{sn_num}"
        serial_c2m = f"WM-{sn_num}"

        hcn_base = f"{200000 + i}"
        parcel_base = f"P-{50000 + i}"
        acct_base = f"8800{i:06d}"

        hcn_gis, hcn_wms, hcn_c2m = hcn_base, hcn_base, hcn_base
        p_gis, p_wms, p_c2m = parcel_base, parcel_base, parcel_base
        dma_gis, dma_wms, dma_c2m = dma, dma, dma
        dmz_gis, dmz_wms, dmz_c2m = dmz, dmz, dmz
        status_gis = "Active"
        status_c2m = "Active"

        in_gis, in_wms, in_c2m = True, True, True

        bucket = i % 28
        if bucket == 1:
            in_c2m = False
        elif bucket == 2:
            in_wms = False
        elif bucket == 3:
            in_gis = False
        elif bucket == 4:
            in_wms = False
            in_c2m = False
        elif bucket == 5:
            in_gis = False
            in_wms = False
            status_c2m = "Inactive"
        elif bucket == 6:
            in_gis = False
            in_c2m = False
        elif bucket == 7:
            hcn_c2m = f"{900000 + i}"
        elif bucket == 8:
            p_wms = f"P-{80000 + i}"
            p_c2m = f"P-{85000 + i}"
        elif bucket == 9:
            hcn_c2m = f"{910000 + i}"
            p_c2m = f"P-{88000 + i}"
        elif bucket == 10:
            serial_c2m = f"  wm-{sn_num} "
            hcn_c2m = f"00{hcn_base}"
            p_wms = f"p-{50000 + i} "
        elif bucket == 11:
            hcn_c2m = ""
            p_wms = ""
        elif bucket == 12:
            x, y = 0.0, 0.0
        elif bucket == 13:
            x, y = 250000.0, 2100000.0
        elif bucket == 14:
            x, y = np.nan, np.nan
        elif bucket == 15:
            x, y = 561800.0, 2706600.0
        elif bucket == 16 and i > 20:
            x, y = 561800.0, 2706600.0
        elif bucket == 17:
            # Meter replacement candidate (same HCN + Parcel, new Serial in C2M & WMS)
            serial_c2m = f"WM-NEW-{sn_num}"
            serial_wms = f"WM-NEW-{sn_num}"
        elif bucket == 18:
            # DMA mismatch in GIS vs C2M+WMS
            dma_gis = "BAD-99"
        elif bucket == 19:
            # 2-of-3 consensus Parcel fix candidate (GIS+WMS agree, C2M differs)
            p_c2m = f"P-99{i}"

        if in_gis:
            gis_rows.append(
                {
                    "SERIAL_NO": serial_gis,
                    "HOUSE_CONN_NO": hcn_gis,
                    "PARCEL_ID": p_gis,
                    "DMANAME": dma_gis,
                    "DMZNAME": dmz_gis,
                    "ASSETSTATUS": status_gis,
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
                    "ACCOUNT_ID": acct_base,
                    "DMANAME": dma_wms,
                    "DMZNAME": dmz_wms,
                    "DMA_ZONE": district,
                }
            )
        if in_c2m:
            c2m_rows.append(
                {
                    "METER_NUMBER": serial_c2m,
                    "HCN_CODE": hcn_c2m,
                    "PROPERTY_ID": p_c2m,
                    "ACCOUNT_ID": acct_base,
                    "DISTRICT_METERING_AREA": dma_c2m,
                    "DISTRICT_METERING_ZONE": dmz_c2m,
                    "C2M_CUSTOMER_STATUS": status_c2m,
                    "AREA_NAME": district,
                }
            )

    if len(gis_rows) > 5:
        dup_gis = dict(gis_rows[0])
        dup_gis["HOUSE_CONN_NO"] = "299999"
        gis_rows.append(dup_gis)
        gis_rows.append(
            {
                "SERIAL_NO": "",
                "HOUSE_CONN_NO": "299001",
                "PARCEL_ID": "P-59901",
                "DMANAME": "HAR-01",
                "DMZNAME": "HRZ",
                "ASSETSTATUS": "Active",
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
                "ACCOUNT_ID": "8800999999",
                "DISTRICT_METERING_AREA": "QUB-02",
                "DISTRICT_METERING_ZONE": "QBZ",
                "C2M_CUSTOMER_STATUS": "Active",
                "AREA_NAME": "Quba",
            }
        )

    if len(wms_rows) > 5:
        wms_rows.append(dict(wms_rows[2]))

    gis_df = pd.DataFrame(gis_rows)
    wms_df = pd.DataFrame(wms_rows)
    c2m_df = pd.DataFrame(c2m_rows)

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
            DMA="DMANAME",
            DMZ="DMZNAME",
            Lifecycle_Status="ASSETSTATUS",
            X_Coord="X_UTM37N",
            Y_Coord="Y_UTM37N",
            Group_Field="DISTRICT",
        ),
        "WMS": SystemMapping(
            Serial_Number="METER_SERIAL",
            HCN="CONNECTION_NO",
            Parcel_ID="PARCEL_NUMBER",
            Account_ID="ACCOUNT_ID",
            DMA="DMANAME",
            DMZ="DMZNAME",
            Group_Field="DMA_ZONE",
        ),
        "C2M": SystemMapping(
            Serial_Number="METER_NUMBER",
            HCN="HCN_CODE",
            Parcel_ID="PROPERTY_ID",
            Account_ID="ACCOUNT_ID",
            DMA="DISTRICT_METERING_AREA",
            DMZ="DISTRICT_METERING_ZONE",
            Lifecycle_Status="C2M_CUSTOMER_STATUS",
            Group_Field="AREA_NAME",
        ),
    }

    return {"GIS": gis_df, "WMS": wms_df, "C2M": c2m_df}, mappings
