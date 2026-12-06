# BeRAM — Real-Time Road Damage Detection & Automatic Reporting System

> [!IMPORTANT]
> ### 🌐 Live Deployed Application (Render)
> - **Live Web App (Mobile & Desktop)**: **https://beram-road-damage.onrender.com/**
> - **Interactive API Docs (Swagger)**: https://beram-road-damage.onrender.com/docs
> - **Health Check**: https://beram-road-damage.onrender.com/api/health
> - **Video Demo & Application/Model Walkthrough**: [Watch Demo & Summary Video on Google Drive](https://drive.google.com/file/d/1CVQwqSKGjXFAE5DqXLb5a4qZMoDfC7rM/view?usp=sharing)

Mobile-first AI road infrastructure monitoring platform powered by a custom-trained **YOLOv8 segmentation model** (`models/best_baseline.pt`) for real-time **pothole** and **crack** segmentation, multi-frame object tracking, GPS capture, duplicate-safe automatic damage registration, SQLite persistence, and an interactive administrative dashboard & map.

---

## 1. Model Information & Evaluation

- **Weights**: `models/best_baseline.pt` (used strictly read-only; never retrained or modified)
- **Task**: Instance Segmentation (`segment`)
- **Classes**:
  - `0`: `pothole`
  - `1`: `crack`
- **Independent Test Set Evaluation**:
  - **Overall Mask mAP@50**: `69.49%`
  - **Overall Mask mAP@50-95**: `41.39%`
  - **Pothole Mask mAP@50**: `93.50%`
  - **Crack Mask mAP@50**: `45.50%`
- **Training Dataset (1,317 image-label pairs; 921 train / 263 val / 133 test)**:
  - **Pothole Image Segmentation**: 780 images ([Roboflow Universe](https://universe.roboflow.com/project-uyrxf/pothole-image-segmentation-hmej6/dataset/1), CC BY 4.0)
  - **DeepCrack**: 537 images (Liu, Y. et al., 2019, *Neurocomputing*, 338, 139–153, DOI: `10.1016/j.neucom.2019.01.036`)

---

## 2. System Architecture

```text
Live Phone Camera (MediaDevices API) ──► Frame Throttled JPEG (480px) ──► POST /api/live/detect
                                                                                 │
Browser Geolocation API ────────────────┐                                        ▼
                                        │                        YOLOv8s-seg (best_baseline.pt)
Client Multi-Frame Tracker ◄────────────┴─────────────────────── Segmentation Polygons + Confidence
         │
         ▼ (confirmed across N frames)
POST /api/live/register ──► Multi-Factor Duplicate Prevention (track_key + class + GPS + time)
         │                                       │
         ├── New damage ─────────────────────────┼──► Create Report + Save *_orig.jpg / *_seg.jpg
         └── Same damage re-observed ────────────┴──► Increment observation_count & last_observed_at
                                                 │
                                                 ▼
                                         SQLite (data/beram.db)
                                                 │
         ┌───────────────────────────────────────┼───────────────────────────────────────┐
         ▼                                       ▼                                       ▼
   Overview & Analytics               Damage Reports Admin Table                 Leaflet OSM Map
```

### Project Structure

```text
BeRamAssignment/
├── models/
│   └── best_baseline.pt         # Existing trained YOLOv8 segmentation weights
├── backend/
│   ├── config.py                # Paths, thresholds, baseline metrics, tracker defaults
│   ├── database.py              # SQLAlchemy SQLite engine, session & migration guard
│   ├── models.py                # DamageReport & Detection ORM tables
│   ├── schemas.py               # Pydantic request/response contracts
│   ├── inference.py             # YOLOv8 segmentation runner (fast live mode & overlay renderer)
│   ├── tracker.py               # Haversine distance + multi-factor duplicate prevention
│   ├── repository.py            # SQLite persistence & analytics queries separated from routes
│   └── main.py                  # FastAPI /api/* endpoints + static frontend & /media serving
├── frontend/
│   ├── index.html               # 6-section responsive SPA (Overview, Live, Reports, Map, Analytics, Settings)
│   ├── css/styles.css           # Dark-navy monitoring UI styles
│   └── js/
│       ├── api.js               # REST client for /api/*
│       ├── live_tracker.js      # Client-side IoU + centroid multi-frame confirmation tracker
│       ├── camera.js            # Rear camera capture + live segmentation polygon overlay
│       ├── geo.js               # Browser Geolocation API watcher (never fabricates coords)
│       ├── dashboard.js         # Overview, Reports table/modal, Leaflet map, Analytics charts
│       └── app.js               # Pipeline orchestration, measured FPS telemetry, settings
├── tests/
│   └── test_api.py              # Automated API, tracking, duplicate prevention & overlay tests
├── Dockerfile                   # Containerized deployment entrypoint
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 3. Setup & Running Locally

### Prerequisites
- Python 3.10+ (verified on Python 3.12.10)
- `models/best_baseline.pt` present locally

### Install & Run
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (Swagger API docs at `http://localhost:8000/docs`).

> **Mobile HTTPS Requirement**: Mobile browsers require **HTTPS** (or `localhost`) for `getUserMedia` camera streaming and `navigator.geolocation`. Use a reverse proxy or HTTPS tunnel (e.g., `cloudflared tunnel --url http://localhost:8000`) when testing from a smartphone over the network.

---

## 4. API Documentation (`/api/*`)

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Model load status, class names, baseline metrics, SQLite status |
| `GET` | `/api/model-info` | Model configuration, default thresholds, per-class mAP metrics |
| `POST` | `/api/predict` | Full segmentation with mask polygons and base64 annotated JPEG |
| `POST` | `/api/live/detect` | Low-latency live frame segmentation (`imgsz=480`, skips base64 image encoding by default) |
| `POST` | `/api/live/register` | Duplicate-safe automatic registration (creates new report or increments `observation_count`) |
| `GET` | `/api/reports` | Search, filter (`damage_type`, `status`, `source`, `date_from`, `date_to`), and sort reports |
| `GET` | `/api/reports/{id}` | Single report details & detection polygons |
| `POST` | `/api/reports` | Manual image upload report submission |
| `PATCH` | `/api/reports/{id}` | Admin status updates (`Pending Review`, `Verified`, `Resolved`, `Rejected`), notes, coords |
| `DELETE` | `/api/reports/{id}` | Delete report and stored media files |
| `GET` | `/api/analytics/summary` | KPI totals, review counts, and recent detections |
| `GET` | `/api/analytics/damage-distribution` | Distributions by class, status, source, and date |

---

## 5. Deployment (Docker)

```bash
docker build -t beram-road-damage .
docker run -p 8000:8000 beram-road-damage
```

---

## 6. Testing

Run the automated test suite:
```bash
pytest -v
```
