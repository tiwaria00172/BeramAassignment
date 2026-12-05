# BeRAM Road Damage Detection System

Web application built around a pre-trained **YOLOv8 segmentation model** (`models/best_baseline.pt`) to detect and segment **potholes** and **cracks** from road images, attach browser GPS coordinates, store inspection reports in SQLite, and visualize damage reports on an interactive dashboard and map.

---

## Model Summary

- **Weights file**: `models/best_baseline.pt` (used read-only; never retrained or modified)
- **Task**: Instance Segmentation (`segment`)
- **Classes**:
  - `0`: `pothole`
  - `1`: `crack`
- **Reported Independent Test Set Evaluation**:
  - **Mask mAP@50**: `69.49%`
  - **Mask mAP@50-95**: `41.39%`
- **Training Dataset (1,317 image-label pairs; 921 train / 263 val / 133 test)**:
  - **Pothole Image Segmentation**: 780 images ([Roboflow Universe](https://universe.roboflow.com/project-uyrxf/pothole-image-segmentation-hmej6/dataset/1), CC BY 4.0)
  - **DeepCrack**: 537 images (Liu, Y. et al., 2019, *Neurocomputing*, 338, 139–153, DOI: `10.1016/j.neucom.2019.01.036`)

---

## Project Architecture

```text
BeRamAssignment/
├── models/
│   └── best_baseline.pt         # Existing trained YOLOv8 segmentation weights
├── backend/
│   ├── __init__.py
│   ├── config.py                # Paths, thresholds, baseline metrics, color palette
│   ├── database.py              # SQLAlchemy SQLite engine, session & schema init
│   ├── models.py                # DamageReport & Detection ORM tables
│   ├── schemas.py               # Pydantic API contracts
│   ├── inference.py             # YOLOv8 segmentation runner & mask overlay renderer
│   └── main.py                  # FastAPI endpoints, static frontend & /media serving
├── frontend/
│   ├── index.html               # Mobile-responsive SPA (Inspect & Report + Dashboard)
│   ├── css/styles.css           # Responsive field-inspection styles
│   └── js/
│       ├── api.js               # REST client for /health, /predict, /reports, /stats
│       ├── camera.js            # WebRTC getUserMedia rear camera + file upload fallback
│       ├── geo.js               # Browser Geolocation API + manual coordinate fallback
│       ├── dashboard.js         # KPI cards, damage-type filters, Leaflet map & cards
│       └── app.js               # Application state & event wiring
├── data/                        # Auto-created at runtime
│   ├── beram.db                 # SQLite database
│   └── uploads/                 # Saved original (*_orig.jpg) & segmented (*_seg.jpg) images
├── tests/
│   └── test_api.py              # Automated API & inference test suite
├── requirements.txt
└── README.md
```

### Request & Data Flow

1. **Capture / Upload (`frontend/js/camera.js`)**: The user captures a road image via the live phone/browser camera (`getUserMedia` requesting `facingMode: environment`) or selects/takes a photo via the native file input.
2. **Segmentation (`POST /predict` -> `backend/inference.py`)**: FastAPI decodes the image (correcting EXIF orientation), runs `YOLO('models/best_baseline.pt').predict(...)`, extracts polygon masks (`results[0].masks.xy`), computes pixel area and frame coverage %, and renders semi-transparent mask overlays onto an annotated JPEG returned as base64 alongside structured detections.
3. **Geolocation & Report Submission (`POST /reports`)**: The browser requests GPS permission via `navigator.geolocation.getCurrentPosition` (with manual lat/lng fallback), sends the image, coordinates, and optional notes to FastAPI, which stores both original and segmented images in `data/uploads/` and persists report + detection records in SQLite (`data/beram.db`).
4. **Dashboard & Map (`GET /reports`, `GET /stats`)**: Displays total reports, pothole/crack counts, damage-type filters (`all`, `pothole`, `crack`, `any_damage`, `no_damage`), submitted images with original/mask toggles, and an interactive Leaflet map.

---

## Setup & Execution

### 1. Prerequisites
- Python 3.10+ (verified on Python 3.12.10)
- Existing model file present at `models/best_baseline.pt`

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Application
From the project root (`d:\BeRamAssignment`):
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Open in your browser:
- Web UI: `http://localhost:8000`
- Interactive API Docs (Swagger): `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

> **Mobile Camera & GPS Note**: Modern mobile browsers restrict `navigator.mediaDevices.getUserMedia` and `navigator.geolocation` to **HTTPS** or `localhost`. If accessing the server over a LAN IP from a phone (e.g., `http://192.168.x.x:8000`), either serve behind an HTTPS tunnel/reverse proxy or use the built-in **Upload / Phone Photo** button and manual coordinate fields.

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the mobile-responsive web frontend |
| `GET` | `/health` | Returns model load status, task, class names, baseline metrics, and DB status |
| `POST` | `/predict` | Accepts multipart `file` (+ optional `conf`, `iou` query params); returns segmentation detections, polygons, coverage %, counts, and base64 mask-annotated image |
| `POST` | `/reports` | Accepts multipart `file`, optional `latitude`, `longitude`, `location_source`, `notes`, `conf`; runs segmentation and persists report + images to SQLite |
| `GET` | `/reports` | Lists reports with optional `damage_type` (`all`, `pothole`, `crack`, `any_damage`, `no_damage`) |
| `GET` | `/reports/{id}` | Retrieves a single report and its detection polygons |
| `DELETE` | `/reports/{id}` | Deletes a report and its stored images |
| `GET` | `/stats` | Returns aggregated report, pothole, crack, and geotagged counts |

---

## Running Tests

```bash
pytest -v
```

---

## Verification Scope & Limitations

- Local API endpoints, SQLite persistence, and real `models/best_baseline.pt` segmentation inference can be verified locally via `pytest` and HTTP requests.
- Real-world mobile GPS accuracy, field lighting/camera capture on physical phones, HTTPS production deployment, and sustained FPS benchmarks are **not** claimed as verified unless explicitly tested on target hardware and network environments.
