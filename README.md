# Water Meter GIS – WMS – C2M Reconciliation & Gap Analysis System

A production-ready, modular **Streamlit** web application for auditing and reconciling water meter records across **GIS** (File Geodatabase `.gdb`, Shapefile `.shp`, GeoPackage `.gpkg`, GeoJSON, Excel, CSV), **WMS** (Work Management System), and **Oracle Utilities C2M** (Customer to Meter).

Built specifically for utility GIS engineers, data management teams, and billing operations—with native support for **WGS 84 / UTM Zone 37N (`EPSG:32637`, Madinah, Saudi Arabia)** and file uploads up to **1 GB**.

---

## Key Capabilities

1. **Multi-Format Ingestion (Up to 1 GB per File)**
   - **Spatial:** `.gdb.zip` (auto-detects layers/feature classes via `pyogrio`), `.shp.zip` (validates `.shx`/`.dbf`/`.prj`), `.gpkg`, `.geojson`.
   - **Tabular:** `.xlsx`, `.xls`, `.xlsb` (worksheet + configurable header row selector) and `.csv` (auto-detects delimiter and encodings including `cp1256` for Arabic/Windows exports).
   - **Memory-Safe Streaming:** Uploads stream in 8 MB chunks to ephemeral session temp directories rather than duplicating 1 GB buffers in RAM.
   - **Demo Mode:** One-click **"Load Sample Madinah Data"** button generates synthetic GIS, WMS, and C2M datasets with realistic anomalies.

2. **Intelligent Field Mapping & Non-Destructive Normalization**
   - Smart auto-suggestion for `Serial_Number`, `HCN`, `Parcel_ID`, coordinates, and zone/district fields.
   - Save and reload reusable **JSON mapping templates**.
   - Preserves original raw strings & leading zeros (never casts IDs to numeric), while distinguishing **formatting-only differences** from **genuine value mismatches**.

3. **Auditable 2-Way & 3-Way Reconciliation Engine**
   - Full outer join on normalized `Serial_Number` across any 2 or all 3 systems.
   - Zero double-counting in Executive KPIs; multi-issue tagging (`Issues_List`) alongside `Overall_Status`.
   - Directed missing record tables (`GIS→C2M`, `C2M→GIS`, `GIS→WMS`, `WMS→GIS`, `WMS→C2M`, `C2M→WMS`).
   - Duplicate Serial/HCN/Parcel audits & 1-to-many cardinality conflict detection (`1 Serial → Multiple HCNs`, `1 HCN → Multiple Serials`).
   - Blank/null Serial Number isolation in Data Quality Issues.

4. **Spatial QC & Madinah Interactive Map (`EPSG:32637` → `EPSG:4326`)**
   - Detects missing/invalid geometry, `(0, 0)` coordinates, out-of-Madinah bounding box coordinates, and coincident meter locations.
   - Computes cross-system Euclidean distance (in meters) when 2+ systems contain coordinates, with configurable tolerances (`0–1m`, `1–5m`, `>5m`).
   - Interactive WebGL `pydeck` map color-coded by reconciliation status.

5. **Interactive Pivot Builder & Multi-Format Exports**
   - Dynamic custom Pivot Table builder + pre-built executive pivots.
   - **16-Sheet Styled Excel Workbook (`.xlsx`)**: Executive Summary + native OpenPyXL chart, Pivot Analysis, `Master_Pivot_Data` (`ListObject` Excel Table), Master Reconciliation, and dedicated gap/mismatch/duplicate/spatial sheets.
   - **Executive Management PDF (`.pdf`)**: Pure-Python ReportLab + Matplotlib charts, KPI tables, conflict samples, and corrective action recommendations.

---

## Project Architecture

```text
water-meter-gap-analyzer/
├── app.py                        # Guided 4-step Streamlit UI & 5-tab dashboard
├── requirements.txt              # Streamlit Community Cloud-safe dependencies
├── .streamlit/
│   └── config.toml               # maxUploadSize = 1024 (1 GB), theme & XSRF config
├── src/
│   ├── loaders.py                # Chunked streaming ingestion + pyogrio + CRS handling
│   ├── field_mapping.py          # Smart auto-mapper + JSON mapping templates
│   ├── cleaner.py                # Non-destructive string/ID normalization
│   ├── validator.py              # Pre-run schema & data quality checks
│   ├── analyzer.py               # 2-way/3-way reconciliation & duplicate/cardinality engine
│   ├── spatial.py                # UTM 37N spatial QC & cross-system distance checks
│   ├── pivot_engine.py           # Dynamic & preset pivot builder
│   ├── excel_exporter.py         # Multi-sheet styled Excel generator
│   ├── pdf_exporter.py           # Pure-Python executive PDF generator
│   ├── dashboard.py              # Plotly charts, Gap Explorer, Inspector & PyDeck map
│   └── sample_data.py            # Synthetic Madinah demo dataset generator
└── tests/                        # Automated pytest suite covering 14+ edge cases
```

---

## Local Setup & Run Instructions

```bash
# 1. Clone the repository and enter the folder
cd water-meter-gap-analyzer

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated tests
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## Note on 1 GB Uploads & Streamlit Community Cloud

- `.streamlit/config.toml` sets `maxUploadSize = 1024` and `maxMessageSize = 1024` (1 GB).
- **Streamlit Community Cloud (Free Tier):** Public Cloud containers typically provide ~1 GB to ~2.7 GB of RAM. While uploads up to 1 GB are enabled in configuration and streamed to temp disk to minimize RAM overhead, reconciling multiple simultaneous ~1 GB files with hundreds of thousands of geometries is best run **locally** or on a **dedicated container/VM with >= 8 GB RAM**.
- **File Geodatabases (`.gdb`):** Powered by `pyogrio` (no ArcPy or OS-level GDAL installation required). If an ArcGIS `.gdb` uses an unsupported proprietary compression or version, export the feature class to GeoPackage (`.gpkg`), zipped Shapefile (`.shp.zip`), or Excel/CSV.

---

## Deploying to GitHub & Streamlit Community Cloud

1. Push the `water-meter-gap-analyzer/` project to a GitHub repository (public or private).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py` (or `water-meter-gap-analyzer/app.py` if nested in a monorepo).
4. Click **Deploy** — Streamlit Cloud installs `requirements.txt` automatically using self-contained `pyogrio` binary wheels and applies `.streamlit/config.toml`.
