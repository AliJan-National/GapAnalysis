"""Multi-format file ingestion with 1 GB streaming temp storage and CRS handling."""

from __future__ import annotations

import csv
import io
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Optional

import geopandas as gpd
import pandas as pd
import pyogrio
from pyproj import CRS, Transformer

DEFAULT_CRS = "EPSG:32637"
WGS84_CRS = "EPSG:4326"
CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MB streaming chunks for up to 1 GB uploads

SUPPORTED_SPATIAL_EXTS = {".zip", ".gpkg", ".geojson", ".json"}
SUPPORTED_TABULAR_EXTS = {".xlsx", ".xls", ".xlsb", ".csv", ".txt"}
SUPPORTED_EXTS = SUPPORTED_SPATIAL_EXTS | SUPPORTED_TABULAR_EXTS
CSV_ENCODINGS = ["utf-8-sig", "utf-8", "cp1256", "cp1252", "latin1"]
CSV_DELIMITERS = [",", ";", "\t", "|"]


class DataIngestionError(Exception):
    """Raised when an uploaded file cannot be parsed or validated."""


@dataclass
class FileInspection:
    """Metadata discovered from an uploaded file before full loading."""

    file_name: str
    temp_path: str
    extension: str
    kind: str  # "gdb", "shp", "gpkg", "geojson", "excel", "csv"
    size_bytes: int
    layers: list[dict[str, Any]] = field(default_factory=list)
    sheets: list[str] = field(default_factory=list)
    detected_encoding: str = "utf-8-sig"
    detected_delimiter: str = ","
    detected_crs: Optional[str] = None
    crs_missing: bool = False
    resolved_spatial_path: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


def get_session_temp_dir(existing_dir: Optional[str] = None) -> str:
    """Return an existing temp dir or create a fresh session-scoped temp dir."""
    if existing_dir and os.path.isdir(existing_dir):
        return existing_dir
    return tempfile.mkdtemp(prefix="wm_reconcile_")


def cleanup_temp_dir(temp_dir: Optional[str]) -> None:
    """Safely remove a session temporary directory."""
    if temp_dir and os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


def stream_to_temp_file(
    file_obj: BinaryIO | bytes | Path | str,
    file_name: str,
    dest_dir: str,
) -> tuple[str, int]:
    """Stream an uploaded file-like object or path into dest_dir in 8 MB chunks."""
    safe_name = os.path.basename(file_name) or "uploaded_file"
    target_path = os.path.join(dest_dir, safe_name)

    # Avoid overwriting if multiple files share the same name
    if os.path.exists(target_path):
        stem, ext = os.path.splitext(safe_name)
        idx = 1
        while os.path.exists(os.path.join(dest_dir, f"{stem}_{idx}{ext}")):
            idx += 1
        target_path = os.path.join(dest_dir, f"{stem}_{idx}{ext}")

    total_bytes = 0
    if isinstance(file_obj, (str, Path)):
        shutil.copyfile(str(file_obj), target_path)
        total_bytes = os.path.getsize(target_path)
        return target_path, total_bytes

    if isinstance(file_obj, (bytes, bytearray)):
        with open(target_path, "wb") as out_f:
            out_f.write(file_obj)
        return target_path, len(file_obj)

    if hasattr(file_obj, "seek"):
        try:
            file_obj.seek(0)
        except Exception:
            pass

    with open(target_path, "wb") as out_f:
        while True:
            chunk = file_obj.read(CHUNK_SIZE_BYTES)
            if not chunk:
                break
            out_f.write(chunk)
            total_bytes += len(chunk)

    return target_path, total_bytes


def _safe_extract_zip(zip_path: str, extract_dir: str) -> list[str]:
    """Safely extract a zip archive preventing Zip Slip path traversal."""
    extracted: list[str] = []
    base = os.path.abspath(extract_dir)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = os.path.abspath(os.path.join(base, member.filename))
                if not member_path.startswith(base + os.sep) and member_path != base:
                    raise DataIngestionError(
                        f"Unsafe archive entry detected in '{os.path.basename(zip_path)}'."
                    )
                zf.extract(member, base)
                extracted.append(member_path)
    except zipfile.BadZipFile as exc:
        raise DataIngestionError(
            f"'{os.path.basename(zip_path)}' is not a valid ZIP archive."
        ) from exc
    return extracted


def _find_gdb_dir(root_dir: str) -> Optional[str]:
    """Locate a .gdb directory inside an extracted archive tree."""
    for current_root, dirs, _ in os.walk(root_dir):
        for d in dirs:
            if d.lower().endswith(".gdb"):
                return os.path.join(current_root, d)
    return None


def _find_shapefile(root_dir: str) -> Optional[str]:
    """Locate a .shp file inside an extracted archive tree and validate sidecars."""
    for current_root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".shp") and not f.startswith("._"):
                return os.path.join(current_root, f)
    return None


def _list_spatial_layers(spatial_path: str) -> list[dict[str, Any]]:
    """List layers in a .gdb or .gpkg using pyogrio."""
    try:
        raw_layers = pyogrio.list_layers(spatial_path)
    except Exception as exc:
        raise DataIngestionError(
            f"Unable to read spatial container '{os.path.basename(spatial_path)}': {exc}. "
            "If this is an ArcGIS File Geodatabase using an unsupported compression/version, "
            "export the feature class to GeoPackage (.gpkg), zipped Shapefile (.shp.zip), or Excel/CSV."
        ) from exc

    layers: list[dict[str, Any]] = []
    for row in raw_layers:
        layer_name = str(row[0])
        geom_type = str(row[1]) if len(row) > 1 and row[1] is not None else "Unknown"
        feature_count: Optional[int] = None
        crs_str: Optional[str] = None
        try:
            info = pyogrio.read_info(spatial_path, layer=layer_name)
            feature_count = info.get("features")
            crs_str = info.get("crs")
        except Exception:
            pass
        layers.append(
            {
                "name": layer_name,
                "geometry_type": geom_type,
                "features": feature_count,
                "crs": crs_str,
            }
        )
    return layers


def _detect_csv_format(file_path: str) -> tuple[str, str]:
    """Detect encoding and delimiter from the first 64 KB of a CSV/text file."""
    with open(file_path, "rb") as f:
        sample_bytes = f.read(65536)

    if not sample_bytes:
        raise DataIngestionError(f"File '{os.path.basename(file_path)}' is empty.")

    detected_encoding = "latin1"
    decoded_text = ""
    for enc in CSV_ENCODINGS:
        try:
            decoded_text = sample_bytes.decode(enc)
            detected_encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if not decoded_text:
        decoded_text = sample_bytes.decode("latin1", errors="replace")

    detected_delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(decoded_text, delimiters="".join(CSV_DELIMITERS))
        if dialect.delimiter in CSV_DELIMITERS:
            detected_delimiter = dialect.delimiter
    except csv.Error:
        first_line = decoded_text.splitlines()[0] if decoded_text.splitlines() else ""
        counts = {d: first_line.count(d) for d in CSV_DELIMITERS}
        best = max(counts, key=lambda k: counts[k])
        if counts[best] > 0:
            detected_delimiter = best

    return detected_encoding, detected_delimiter


def _list_excel_sheets(file_path: str, ext: str) -> list[str]:
    """List worksheet names without loading full workbook data into memory."""
    try:
        if ext == ".xlsx":
            import openpyxl

            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            sheets = list(wb.sheetnames)
            wb.close()
            return sheets
        if ext == ".xls":
            xl = pd.ExcelFile(file_path, engine="xlrd")
            return list(xl.sheet_names)
        if ext == ".xlsb":
            xl = pd.ExcelFile(file_path, engine="pyxlsb")
            return list(xl.sheet_names)
    except Exception as exc:
        raise DataIngestionError(
            f"Unable to read Excel workbook '{os.path.basename(file_path)}': {exc}"
        ) from exc
    return []


def inspect_uploaded_file(
    file_obj: BinaryIO | bytes | Path | str,
    file_name: str,
    session_temp_dir: str,
) -> FileInspection:
    """Save an uploaded file to temp storage and inspect layers/sheets/encoding."""
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise DataIngestionError(
            f"Unsupported file format '{ext}' for '{file_name}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTS))}."
        )

    temp_path, size_bytes = stream_to_temp_file(file_obj, file_name, session_temp_dir)
    if size_bytes == 0:
        raise DataIngestionError(f"Uploaded file '{file_name}' is empty (0 bytes).")

    if ext == ".zip":
        extract_dir = tempfile.mkdtemp(prefix="unzipped_", dir=session_temp_dir)
        _safe_extract_zip(temp_path, extract_dir)

        gdb_dir = _find_gdb_dir(extract_dir)
        if gdb_dir:
            layers = _list_spatial_layers(gdb_dir)
            if not layers:
                raise DataIngestionError(
                    f"No feature classes or layers were found inside '{file_name}'."
                )
            first_crs = layers[0].get("crs")
            return FileInspection(
                file_name=file_name,
                temp_path=temp_path,
                extension=ext,
                kind="gdb",
                size_bytes=size_bytes,
                layers=layers,
                detected_crs=first_crs,
                crs_missing=first_crs is None,
                resolved_spatial_path=gdb_dir,
            )

        shp_path = _find_shapefile(extract_dir)
        if shp_path:
            stem = os.path.splitext(shp_path)[0]
            missing_sidecars = [
                s for s in (".shx", ".dbf") if not os.path.exists(stem + s)
            ]
            warnings: list[str] = []
            if missing_sidecars:
                raise DataIngestionError(
                    f"Shapefile archive '{file_name}' is missing required sidecar file(s): "
                    f"{', '.join(missing_sidecars)}."
                )
            prj_exists = os.path.exists(stem + ".prj")
            if not prj_exists:
                warnings.append(
                    f"'{file_name}' has no .prj file; assuming {DEFAULT_CRS} unless overridden."
                )
            info = {}
            try:
                info = pyogrio.read_info(shp_path)
            except Exception:
                pass
            detected_crs = info.get("crs")
            return FileInspection(
                file_name=file_name,
                temp_path=temp_path,
                extension=ext,
                kind="shp",
                size_bytes=size_bytes,
                layers=[
                    {
                        "name": os.path.splitext(os.path.basename(shp_path))[0],
                        "geometry_type": info.get("geometry_type", "Unknown"),
                        "features": info.get("features"),
                        "crs": detected_crs,
                    }
                ],
                detected_crs=detected_crs,
                crs_missing=not prj_exists or detected_crs is None,
                resolved_spatial_path=shp_path,
                warnings=warnings,
            )

        raise DataIngestionError(
            f"ZIP archive '{file_name}' does not contain a '.gdb' folder or '.shp' dataset."
        )

    if ext == ".gpkg":
        layers = _list_spatial_layers(temp_path)
        if not layers:
            raise DataIngestionError(f"GeoPackage '{file_name}' contains no layers.")
        first_crs = layers[0].get("crs")
        return FileInspection(
            file_name=file_name,
            temp_path=temp_path,
            extension=ext,
            kind="gpkg",
            size_bytes=size_bytes,
            layers=layers,
            detected_crs=first_crs,
            crs_missing=first_crs is None,
            resolved_spatial_path=temp_path,
        )

    if ext in {".geojson", ".json"}:
        info = {}
        try:
            info = pyogrio.read_info(temp_path)
        except Exception as exc:
            raise DataIngestionError(
                f"Unable to read GeoJSON '{file_name}': {exc}"
            ) from exc
        detected_crs = info.get("crs") or WGS84_CRS
        return FileInspection(
            file_name=file_name,
            temp_path=temp_path,
            extension=ext,
            kind="geojson",
            size_bytes=size_bytes,
            layers=[
                {
                    "name": info.get("layer_name", "geojson"),
                    "geometry_type": info.get("geometry_type", "Unknown"),
                    "features": info.get("features"),
                    "crs": detected_crs,
                }
            ],
            detected_crs=detected_crs,
            crs_missing=False,
            resolved_spatial_path=temp_path,
        )

    if ext in {".xlsx", ".xls", ".xlsb"}:
        sheets = _list_excel_sheets(temp_path, ext)
        if not sheets:
            raise DataIngestionError(f"Excel file '{file_name}' contains no worksheets.")
        return FileInspection(
            file_name=file_name,
            temp_path=temp_path,
            extension=ext,
            kind="excel",
            size_bytes=size_bytes,
            sheets=sheets,
        )

    # CSV / TXT
    enc, delim = _detect_csv_format(temp_path)
    return FileInspection(
        file_name=file_name,
        temp_path=temp_path,
        extension=ext,
        kind="csv",
        size_bytes=size_bytes,
        detected_encoding=enc,
        detected_delimiter=delim,
    )


def _extract_spatial_coordinates(
    gdf: gpd.GeoDataFrame | pd.DataFrame,
    source_crs: Optional[str],
    target_utm_crs: str = DEFAULT_CRS,
) -> pd.DataFrame:
    """Extract raw X/Y, UTM37N X/Y, WGS84 Lon/Lat, and geometry validity flags."""
    has_geom = isinstance(gdf, gpd.GeoDataFrame) and (gdf.geometry is not None)
    if not has_geom:
        df = pd.DataFrame(gdf.copy())
        for col in df.columns:
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v))
        n = len(df)
        df["_has_geometry_col"] = False
        df["_geom_missing"] = False
        df["_geom_invalid"] = False
        df["_x_raw"] = float("nan")
        df["_y_raw"] = float("nan")
        df["_x_utm37n"] = float("nan")
        df["_y_utm37n"] = float("nan")
        df["_lon"] = float("nan")
        df["_lat"] = float("nan")
        df["_source_crs"] = source_crs or ""
        df["_source_row"] = range(1, n + 1)
        return df

    df = pd.DataFrame(gdf.drop(columns=[gdf.geometry.name], errors="ignore"))
    # Preserve every attribute column as clean string while keeping empty/null distinct
    for col in df.columns:
        df[col] = df[col].map(lambda v: "" if pd.isna(v) else str(v))

    geom = gdf.geometry
    n = len(gdf)
    geom_missing = geom.isna() | geom.is_empty
    geom_valid = (~geom_missing) & geom.is_valid

    xs = pd.Series(float("nan"), index=gdf.index, dtype="float64")
    ys = pd.Series(float("nan"), index=gdf.index, dtype="float64")

    valid_idx = gdf.index[~geom_missing]
    if len(valid_idx) > 0:
        valid_geom = geom.loc[valid_idx]
        # Safely support Point and non-Point geometries (e.g. MultiPoint/Polygon centroid)
        is_point = valid_geom.geom_type == "Point"
        if is_point.all():
            xs.loc[valid_idx] = valid_geom.x.astype("float64")
            ys.loc[valid_idx] = valid_geom.y.astype("float64")
        else:
            pt_geom = valid_geom.where(is_point, valid_geom.representative_point())
            xs.loc[valid_idx] = pt_geom.x.astype("float64")
            ys.loc[valid_idx] = pt_geom.y.astype("float64")

    # Determine effective source CRS
    effective_crs_str: Optional[str] = None
    if gdf.crs is not None:
        effective_crs_str = str(gdf.crs)
    elif source_crs:
        effective_crs_str = source_crs
    else:
        effective_crs_str = target_utm_crs

    x_utm = xs.copy()
    y_utm = ys.copy()
    lon = pd.Series(float("nan"), index=gdf.index, dtype="float64")
    lat = pd.Series(float("nan"), index=gdf.index, dtype="float64")

    finite_mask = xs.notna() & ys.notna() & ~( (xs == 0.0) & (ys == 0.0) )
    if finite_mask.any():
        try:
            src_crs_obj = CRS.from_user_input(effective_crs_str)
            utm_crs_obj = CRS.from_user_input(target_utm_crs)
            wgs_crs_obj = CRS.from_user_input(WGS84_CRS)

            valid_x = xs.loc[finite_mask].to_numpy()
            valid_y = ys.loc[finite_mask].to_numpy()

            if src_crs_obj != utm_crs_obj:
                t_utm = Transformer.from_crs(src_crs_obj, utm_crs_obj, always_xy=True)
                ux, uy = t_utm.transform(valid_x, valid_y)
                x_utm.loc[finite_mask] = ux
                y_utm.loc[finite_mask] = uy

            t_wgs = Transformer.from_crs(utm_crs_obj, wgs_crs_obj, always_xy=True)
            lx, ly = t_wgs.transform(
                x_utm.loc[finite_mask].to_numpy(),
                y_utm.loc[finite_mask].to_numpy(),
            )
            lon.loc[finite_mask] = lx
            lat.loc[finite_mask] = ly
        except Exception:
            pass

    df["_geom_missing"] = geom_missing.to_numpy()
    df["_geom_invalid"] = (~geom_valid & ~geom_missing).to_numpy()
    df["_x_raw"] = xs.to_numpy()
    df["_y_raw"] = ys.to_numpy()
    df["_x_utm37n"] = x_utm.to_numpy()
    df["_y_utm37n"] = y_utm.to_numpy()
    df["_lon"] = lon.to_numpy()
    df["_lat"] = lat.to_numpy()
    df["_has_geometry_col"] = True
    df["_source_crs"] = effective_crs_str
    df["_source_row"] = range(1, n + 1)
    return df


def load_dataframe_from_inspection(
    inspection: FileInspection,
    layer_name: Optional[str] = None,
    sheet_name: Optional[str] = None,
    header_row: int = 1,
    encoding: Optional[str] = None,
    delimiter: Optional[str] = None,
    crs_override: Optional[str] = None,
    target_utm_crs: str = DEFAULT_CRS,
    nrows_preview: Optional[int] = None,
) -> pd.DataFrame:
    """Load an inspected file into a normalized string-preserving DataFrame."""
    header_idx = max(0, int(header_row) - 1)

    if inspection.kind in {"gdb", "shp", "gpkg", "geojson"}:
        spatial_path = inspection.resolved_spatial_path or inspection.temp_path
        target_layer = layer_name or (
            inspection.layers[0]["name"] if inspection.layers else None
        )
        read_kwargs: dict[str, Any] = {}
        if inspection.kind in {"gdb", "gpkg"} and target_layer:
            read_kwargs["layer"] = target_layer
        if nrows_preview is not None:
            read_kwargs["max_features"] = nrows_preview

        try:
            gdf = pyogrio.read_dataframe(spatial_path, **read_kwargs)
        except Exception as exc:
            raise DataIngestionError(
                f"Failed to load layer '{target_layer}' from '{inspection.file_name}': {exc}"
            ) from exc

        if gdf.empty:
            raise DataIngestionError(
                f"Layer '{target_layer or inspection.file_name}' contains 0 records."
            )

        effective_crs = crs_override or inspection.detected_crs or target_utm_crs
        if gdf.crs is None and effective_crs:
            gdf = gdf.set_crs(effective_crs, allow_override=True)
        elif crs_override:
            gdf = gdf.set_crs(crs_override, allow_override=True)

        df = _extract_spatial_coordinates(
            gdf, source_crs=effective_crs, target_utm_crs=target_utm_crs
        )
        df["_source_file"] = inspection.file_name
        return df

    if inspection.kind == "excel":
        target_sheet = sheet_name or (
            inspection.sheets[0] if inspection.sheets else 0
        )
        engine = {".xlsx": "openpyxl", ".xls": "xlrd", ".xlsb": "pyxlsb"}.get(
            inspection.extension
        )
        try:
            df = pd.read_excel(
                inspection.temp_path,
                sheet_name=target_sheet,
                header=header_idx,
                dtype=str,
                keep_default_na=False,
                engine=engine,
                nrows=nrows_preview,
            )
        except Exception as exc:
            raise DataIngestionError(
                f"Failed to read worksheet '{target_sheet}' from '{inspection.file_name}': {exc}"
            ) from exc

    elif inspection.kind == "csv":
        enc = encoding or inspection.detected_encoding
        delim = delimiter or inspection.detected_delimiter
        try:
            df = pd.read_csv(
                inspection.temp_path,
                sep=delim,
                encoding=enc,
                header=header_idx,
                dtype=str,
                keep_default_na=False,
                nrows=nrows_preview,
                low_memory=False,
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                inspection.temp_path,
                sep=delim,
                encoding="latin1",
                header=header_idx,
                dtype=str,
                keep_default_na=False,
                nrows=nrows_preview,
                low_memory=False,
            )
        except Exception as exc:
            raise DataIngestionError(
                f"Failed to parse CSV '{inspection.file_name}': {exc}"
            ) from exc
    else:
        raise DataIngestionError(f"Unsupported file kind '{inspection.kind}'.")

    if df.empty:
        raise DataIngestionError(
            f"Dataset '{inspection.file_name}' contains 0 data rows after header row {header_row}."
        )

    # Deduplicate/stringify column names cleanly
    df.columns = [str(c).strip() for c in df.columns]
    df["_has_geometry_col"] = False
    df["_geom_missing"] = False
    df["_geom_invalid"] = False
    df["_x_raw"] = float("nan")
    df["_y_raw"] = float("nan")
    df["_x_utm37n"] = float("nan")
    df["_y_utm37n"] = float("nan")
    df["_lon"] = float("nan")
    df["_lat"] = float("nan")
    df["_source_crs"] = crs_override or ""
    df["_source_file"] = inspection.file_name
    df["_source_row"] = range(header_row + 1, header_row + 1 + len(df))
    return df


def concat_system_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate multiple uploaded files for the same system cleanly."""
    if not frames:
        raise DataIngestionError("No data frames provided for concatenation.")
    if len(frames) == 1:
        return frames[0].reset_index(drop=True)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    for col in combined.columns:
        if not col.startswith("_"):
            combined[col] = combined[col].fillna("").astype(str)
    return combined
