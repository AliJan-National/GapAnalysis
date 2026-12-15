"""Intelligent column mapping auto-suggestion and reusable JSON templates."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional

FIELD_ALIASES: dict[str, list[str]] = {
    "Serial_Number": [
        "serial_number",
        "serial_no",
        "serialno",
        "serialnumber",
        "serial",
        "meter_serial",
        "meter_serial_no",
        "meter_number",
        "meter_no",
        "meterno",
        "meter_id",
        "meterid",
        "badge_nbr",
        "badge_number",
        "mtr_ser_no",
        "sn",
    ],
    "HCN": [
        "hcn",
        "hcn_code",
        "hcn_no",
        "hcn_number",
        "ccb_hcn",
        "house_conn_no",
        "house_connection_no",
        "house_connection_number",
        "house_connection",
        "connection_no",
        "connection_number",
        "conn_no",
        "premise_id",
        "account_hcn",
    ],
    "Parcel_ID": [
        "parcel_id",
        "parcelid",
        "parcel_no",
        "parcel_number",
        "parcel",
        "ccb_parcel_id",
        "property_id",
        "property_no",
        "plot_id",
        "plot_no",
        "land_id",
        "cadastral_id",
    ],
    "Account_ID": [
        "account_id",
        "accountid",
        "account_no",
        "acct_id",
        "ccb_account_id",
        "customer_account",
    ],
    "DMA": [
        "dmaname",
        "dma_name",
        "dma",
        "district_metering_area",
        "dma_code",
    ],
    "DMZ": [
        "dmzname",
        "dmz_name",
        "dmz",
        "district_metering_zone",
        "dmz_code",
    ],
    "Lifecycle_Status": [
        "c2m_customer_status",
        "meter_status",
        "assetstatus",
        "asset_status",
        "water_sa_status",
        "customer_status",
        "status",
    ],
    "X_Coord": [
        "x_utm37n",
        "xcoordinate",
        "xcoord",
        "x_coord",
        "x_coordinate",
        "easting",
        "utm_x",
        "utm_e",
        "coord_x",
        "point_x",
        "x",
    ],
    "Y_Coord": [
        "y_utm37n",
        "ycoordinate",
        "ycoord",
        "y_coord",
        "y_coordinate",
        "northing",
        "utm_y",
        "utm_n",
        "coord_y",
        "point_y",
        "y",
    ],
    "Latitude": ["latitude", "lat", "y_wgs84", "lat_dd"],
    "Longitude": ["longitude", "lon", "lng", "long", "x_wgs84", "lon_dd"],
    "Group_Field": [
        "district",
        "district_name",
        "branch_name",
        "area",
        "area_name",
        "zone",
        "sector",
        "quarter",
        "neighborhood",
        "city",
    ],
}

CORE_SINGLE_FIELDS = [
    "Serial_Number",
    "HCN",
    "Parcel_ID",
    "Account_ID",
    "DMA",
    "DMZ",
    "Lifecycle_Status",
    "X_Coord",
    "Y_Coord",
    "Latitude",
    "Longitude",
    "Group_Field",
]


@dataclass
class SystemMapping:
    """Field mapping configuration for a single source system."""

    Serial_Number: Optional[str] = None
    HCN: Optional[str] = None
    Parcel_ID: Optional[str] = None
    Account_ID: Optional[str] = None
    DMA: Optional[str] = None
    DMZ: Optional[str] = None
    Lifecycle_Status: Optional[str] = None
    X_Coord: Optional[str] = None
    Y_Coord: Optional[str] = None
    Latitude: Optional[str] = None
    Longitude: Optional[str] = None
    Group_Field: Optional[str] = None
    Additional_Fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "Serial_Number": self.Serial_Number,
            "HCN": self.HCN,
            "Parcel_ID": self.Parcel_ID,
            "Account_ID": self.Account_ID,
            "DMA": self.DMA,
            "DMZ": self.DMZ,
            "Lifecycle_Status": self.Lifecycle_Status,
            "X_Coord": self.X_Coord,
            "Y_Coord": self.Y_Coord,
            "Latitude": self.Latitude,
            "Longitude": self.Longitude,
            "Group_Field": self.Group_Field,
            "Additional_Fields": list(self.Additional_Fields),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SystemMapping":
        return cls(
            Serial_Number=data.get("Serial_Number"),
            HCN=data.get("HCN"),
            Parcel_ID=data.get("Parcel_ID"),
            Account_ID=data.get("Account_ID"),
            DMA=data.get("DMA"),
            DMZ=data.get("DMZ"),
            Lifecycle_Status=data.get("Lifecycle_Status"),
            X_Coord=data.get("X_Coord"),
            Y_Coord=data.get("Y_Coord"),
            Latitude=data.get("Latitude"),
            Longitude=data.get("Longitude"),
            Group_Field=data.get("Group_Field"),
            Additional_Fields=list(data.get("Additional_Fields") or []),
        )


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def suggest_column_for_field(
    columns: list[str],
    logical_field: str,
    exclude: Optional[set[str]] = None,
) -> tuple[Optional[str], float]:
    """Return (best_column, confidence_0_to_1) for a logical field."""
    available = [
        c for c in columns if not c.startswith("_") and (not exclude or c not in exclude)
    ]
    if not available:
        return None, 0.0

    aliases = FIELD_ALIASES.get(logical_field, [])
    norm_map = {c: _norm_col(c) for c in available}

    # 1. Exact alias match
    for alias in aliases:
        for col, n_col in norm_map.items():
            if n_col == alias:
                return col, 1.0

    # 2. Substring / token match (avoid overly short aliases like 'x', 'y')
    best_col: Optional[str] = None
    best_score = 0.0
    for col, n_col in norm_map.items():
        for alias in aliases:
            if len(alias) >= 3 and (alias in n_col or n_col in alias):
                score = 0.88 if len(n_col) >= 3 else 0.7
                if score > best_score:
                    best_score = score
                    best_col = col
            else:
                ratio = SequenceMatcher(None, n_col, alias).ratio()
                if ratio > best_score:
                    best_score = ratio
                    best_col = col

    if best_score >= 0.72:
        return best_col, round(best_score, 2)
    return None, 0.0


def auto_suggest_mapping(columns: list[str]) -> tuple[SystemMapping, dict[str, float]]:
    """Auto-suggest a full SystemMapping and per-field confidence scores."""
    used: set[str] = set()
    mapping_dict: dict[str, Any] = {}
    confidences: dict[str, float] = {}

    for logical in CORE_SINGLE_FIELDS:
        col, conf = suggest_column_for_field(columns, logical, exclude=used)
        mapping_dict[logical] = col
        confidences[logical] = conf
        if col:
            used.add(col)

    return SystemMapping.from_dict(mapping_dict), confidences


def filter_mapping_to_columns(
    mapping: SystemMapping, columns: list[str]
) -> SystemMapping:
    """Keep only mapped columns that actually exist in the target DataFrame."""
    col_set = set(columns)
    return SystemMapping(
        Serial_Number=mapping.Serial_Number if mapping.Serial_Number in col_set else None,
        HCN=mapping.HCN if mapping.HCN in col_set else None,
        Parcel_ID=mapping.Parcel_ID if mapping.Parcel_ID in col_set else None,
        Account_ID=mapping.Account_ID if mapping.Account_ID in col_set else None,
        DMA=mapping.DMA if mapping.DMA in col_set else None,
        DMZ=mapping.DMZ if mapping.DMZ in col_set else None,
        Lifecycle_Status=mapping.Lifecycle_Status if mapping.Lifecycle_Status in col_set else None,
        X_Coord=mapping.X_Coord if mapping.X_Coord in col_set else None,
        Y_Coord=mapping.Y_Coord if mapping.Y_Coord in col_set else None,
        Latitude=mapping.Latitude if mapping.Latitude in col_set else None,
        Longitude=mapping.Longitude if mapping.Longitude in col_set else None,
        Group_Field=mapping.Group_Field if mapping.Group_Field in col_set else None,
        Additional_Fields=[f for f in mapping.Additional_Fields if f in col_set],
    )


def export_mapping_template(mappings: dict[str, SystemMapping]) -> str:
    """Serialize all systems' mappings to a reusable JSON template string."""
    payload = {
        "schema_version": "1.1",
        "systems": {sys_name: m.to_dict() for sys_name, m in mappings.items()},
    }
    return json.dumps(payload, indent=2)


def import_mapping_template(json_text: str) -> dict[str, SystemMapping]:
    """Parse a JSON mapping template back into SystemMapping objects."""
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid mapping template JSON: {exc}") from exc

    systems_raw = payload.get("systems")
    if not isinstance(systems_raw, dict):
        raise ValueError("Mapping template JSON must contain a 'systems' object.")

    result: dict[str, SystemMapping] = {}
    for sys_name, cfg in systems_raw.items():
        if isinstance(cfg, dict):
            result[sys_name] = SystemMapping.from_dict(cfg)
    return result
