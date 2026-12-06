# BeRAM — AI-Powered Real-Time Road Damage Detection & Automatic Reporting System

> [!IMPORTANT]
> ### 🌐 Live Deployment, API Docs, Demo Video & Drive Folder
> - **Live Web Application (Render)**: **https://beram-road-damage.onrender.com/**
> - **Interactive API Docs (Swagger UI)**: https://beram-road-damage.onrender.com/docs
> - **Health Check Endpoint**: https://beram-road-damage.onrender.com/api/health
> - **GitHub Repository**: https://github.com/tiwaria00172/BeramAassignment
> - **Demo & Walkthrough Video**: [Watch Demo & Model Summary on Google Drive](https://drive.google.com/file/d/1CVQwqSKGjXFAE5DqXLb5a4qZMoDfC7rM/view?usp=sharing)
> - **Google Drive Project & Training Folder**: **[Open Shared Google Drive Folder](https://drive.google.com/drive/folders/1UsMg3tDro8yMUkpeeBrbrpyyHKLdJhmZ?usp=sharing)** (`https://drive.google.com/drive/folders/1UsMg3tDro8yMUkpeeBrbrpyyHKLdJhmZ?usp=sharing`)

---

## 1. Project Overview

**BeRAM (Road Damage Detection System)** is a mobile-first web application built around a custom-trained **YOLOv8s-seg** instance segmentation model (`models/best_baseline.pt`) for real-time detection and pixel-level mask segmentation of **potholes** and **road cracks**. Designed for smartphone field monitoring, the platform captures live camera video, segments road defects, tracks unique instances across frames, captures browser GPS coordinates, automatically registers confirmed damage reports without manual per-frame submission, prevents duplicate entries, stores reports in SQLite, and visualizes everything on an interactive map and administrative dashboard.

---

## 2. Problem Statement

Manual road-surface inspection is slow, labor-intensive, subjective, and difficult to georeference accurately at scale. Simple image-classification or bounding-box pipelines also fail to capture the irregular shapes of potholes and cracks or prevent duplicate reports when scanning continuously along a road corridor.

---

## 3. Project Objectives

1. Deploy a pre-trained custom YOLOv8s-seg model (`models/best_baseline.pt`) read-only without retraining or altering model weights.
2. Perform continuous smartphone camera inference with real-time segmentation mask overlays (`pothole` and `crack`).
3. Confirm detections across multiple frames and automatically register unique road-damage reports with browser GPS coordinates.
4. Prevent duplicate report creation when the same damage appears across consecutive frames or nearby re-observations.
5. Persist reports, detection polygons, timestamps, and images in SQLite and expose management APIs for an interactive map and admin dashboard.

---

## 4. Key Features

- **Real-Time Mobile Camera Segmentation**: Rear-camera WebRTC capture (`facingMode: environment`), throttled non-overlapping frame inference (`POST /api/live/detect`), client-side segmentation polygon overlay, and live measured FPS + latency telemetry.
- **Automatic Duplicate-Safe Registration**: Multi-frame object tracker (`frontend/js/live_tracker.js`) + server-side multi-factor deduplication (`backend/tracker.py`: visual `track_key` + `damage_type` + Haversine GPS proximity + temporal window) that increments `observation_count` and updates `last_observed_at` instead of creating duplicate reports.
- **Browser GPS Integration**: High-accuracy `navigator.geolocation` tracking without fabricated fallback coordinates (explicitly marks `location_status: awaiting_location` if GPS is denied or unavailable).
- **Manual Image Upload**: Supports still photo capture/upload (`POST /api/reports`) using the same segmentation and SQLite persistence pipeline.
- **6-Section Admin Dashboard & Map**: **Overview**, **Live Monitoring**, **Damage Reports** (search, filter, sort, status workflow: `Pending Review`, `Verified`, `Resolved`, `Rejected`), **Interactive Map** (Leaflet + OpenStreetMap), **Analytics**, and **Settings**.

---

## 5. System Architecture

```text
Live Phone Camera (MediaDevices API) ──► Throttled JPEG Frame (480px) ──► POST /api/live/detect
                                                                                   │
Browser Geolocation API ────────────────┐                                          ▼
                                        │                          YOLOv8s-seg (best_baseline.pt)
Client Multi-Frame Tracker ◄────────────┴───────────────────────── Segmentation Polygons + Confidence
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

---

## 6. Technology Stack

- **Machine Learning & Vision**: Python 3.12, Ultralytics YOLOv8 (`8.4.227`), PyTorch, OpenCV, NumPy, Pillow
- **Backend**: FastAPI, Uvicorn, SQLAlchemy 2.0, Pydantic, SQLite
- **Frontend**: Responsive HTML5 / CSS3 / Vanilla ES Modules, Browser MediaDevices API, Browser Geolocation API
- **Mapping**: Leaflet.js + OpenStreetMap
- **Containerization & Testing**: Docker, Pytest, HTTPX

---

## 7. YOLO Model & Classes

- **Weights**: `models/best_baseline.pt` (also mirrored at `models/best.pt` for CLI compatibility; SHA-256 `83ec49acd1088eed2fa7ca2795376d0c84c19ba599858f6192c3becaf26b9155`)
- **Architecture**: `yolov8s-seg.pt` (`task: segment`)
- **Classes**:
  - `0`: `pothole`
  - `1`: `crack`

---

## 8. Dataset Information

| Source | Images | Class |
| --- | ---: | --- |
| Roboflow Pothole Image Segmentation | 780 | `pothole` (`0`) |
| DeepCrack | 537 | `crack` (`1`) |
| **Total Combined Image-Label Pairs** | **1,317** | **2 classes** |

- **Training Split**: `921` images
- **Validation Split**: `263` images
- **Independent Test Split**: `133` images

---

## 9. Training Methodology

Trained in Google Colab on an **NVIDIA Tesla T4** GPU starting from pretrained `yolov8s-seg.pt` weights for **50 epochs** (`imgsz=640`, `batch=8`, `AdamW`, `lr0=0.001667`, `amp=True`, `seed=42`, mosaic/HSV/flip augmentations). Full configuration and checkpoint metrics are documented in [training_outputs/training_report.md](training_outputs/training_report.md).

---

## 10. Independent Test Metrics (133 Held-Out Test Images)

| Scope | Mask Precision | Mask Recall | Mask mAP@50 | Mask mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| **Overall** | `0.772` | `0.655` | **`0.6949` (69.49%)** | **`0.4139` (41.39%)** |
| **Pothole (`0`)** | `0.911` | `0.880` | **`0.935` (93.50%)** | `0.656` (65.60%) |
| **Crack (`1`)** | `0.633` | `0.431` | **`0.455` (45.50%)** | `0.172` (17.20%) |

---

## 11. Visual Evidence & Deliverables

- Training report and verified model metadata: [training_outputs/training_report.md](training_outputs/training_report.md), [training_outputs/test_metrics.txt](training_outputs/test_metrics.txt), [training_outputs/model_info.txt](training_outputs/model_info.txt)
- Live walkthrough & demo recording: [Google Drive Demo Video](https://drive.google.com/file/d/1CVQwqSKGjXFAE5DqXLb5a4qZMoDfC7rM/view?usp=sharing)
- **Shared Google Drive Folder (Project & Training Resources)**: [Open Google Drive Folder](https://drive.google.com/drive/folders/1UsMg3tDro8yMUkpeeBrbrpyyHKLdJhmZ?usp=sharing)

### Training Curves (`training_outputs/results.png`)
![Training and Validation Results](training_outputs/results.png)

### Confusion Matrix (`training_outputs/confusion_matrix.png`)
![Confusion Matrix](training_outputs/confusion_matrix.png)

### Validation Segmentation Predictions (`training_outputs/val_predictions.jpg`)
![Validation Predictions](training_outputs/val_predictions.jpg)

---

## 12. Installation Instructions

```bash
git clone https://github.com/tiwaria00172/BeramAassignment.git
cd BeramAassignment

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 13. Local Execution Instructions

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`).

Or run via Docker:

```bash
docker build -t beram-road-damage .
docker run -p 10000:10000 beram-road-damage
```

> **Mobile Camera & GPS Note**: Mobile browsers require **HTTPS** (or `localhost`) for `getUserMedia` camera streaming and `navigator.geolocation`. Use the deployed HTTPS Render URL (`https://beram-road-damage.onrender.com/`) when testing from a smartphone.

---

## 14. API Endpoint Documentation

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Model load status, classes, baseline metrics, SQLite status |
| `GET` | `/api/model-info` | Detailed model metadata and evaluation metrics |
| `POST` | `/api/predict` | Full image segmentation with polygon masks and base64 overlay |
| `POST` | `/api/live/detect` | Low-latency live frame inference (`imgsz=480` default) |
| `POST` | `/api/live/register` | Duplicate-safe automatic report creation or observation update |
| `GET` | `/api/reports` | Search, filter (`damage_type`, `status`, `source`, dates), and sort reports |
| `GET` | `/api/reports/{report_id}` | Single report details and detection polygons |
| `POST` | `/api/reports` | Manual image upload report submission |
| `PATCH` | `/api/reports/{report_id}` | Admin status (`Pending Review`, `Verified`, `Resolved`, `Rejected`), notes, coords |
| `DELETE` | `/api/reports/{report_id}` | Delete report and stored media files |
| `GET` | `/api/analytics/summary` | Dashboard KPI totals, status counts, and recent reports |
| `GET` | `/api/analytics/damage-distribution` | Distributions by class, status, capture source, and date |
| `GET` | `/api/map/road-health` | Road-health density clusters & geotagged markers (`damage_type`, `severity`, `status`, `date_from`, `date_to`) |

---

## 15. Live Deployment Links

- **Application**: https://beram-road-damage.onrender.com/
- **API Documentation (Swagger UI)**: https://beram-road-damage.onrender.com/docs
- **Health Endpoint**: https://beram-road-damage.onrender.com/api/health

---

## 16. Demo Video Link

- **Video Demo & Application/Model Summary**: https://drive.google.com/file/d/1CVQwqSKGjXFAE5DqXLb5a4qZMoDfC7rM/view?usp=sharing

---

## 17. Repository Structure

```text
BeRamAssignment/
├── backend/
│   ├── __init__.py
│   ├── assets/
│   │   ├── face_detection_yunet_2023mar.onnx
│   │   └── yolo-v9-t-384-license-plates-end2end.onnx
│   ├── config.py
│   ├── database.py
│   ├── inference.py
│   ├── main.py
│   ├── models.py
│   ├── privacy.py
│   ├── repository.py
│   ├── schemas.py
│   ├── severity.py
│   └── tracker.py
├── frontend/
│   ├── index.html
│   ├── manifest.json
│   ├── sw.js
│   ├── css/styles.css
│   └── js/
│       ├── api.js
│       ├── app.js
│       ├── camera.js
│       ├── dashboard.js
│       ├── geo.js
│       ├── live_tracker.js
│       └── offline_db.js
├── models/
│   ├── best_baseline.pt
│   ├── best_baseline.onnx
│   └── best.pt
├── scripts/
│   └── benchmark_onnx.py
├── training_outputs/
│   ├── best.pt
│   ├── confusion_matrix.png
│   ├── model_info.txt
│   ├── results.png
│   ├── test_metrics.txt
│   ├── training_report.md
│   └── val_predictions.jpg
├── tests/
│   └── test_api.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── FINAL_SUMMARY.txt
├── predict.py
├── pytest.ini
├── README.md
└── requirements.txt
```

---

## 18. Testing Instructions

Run the automated backend & bonus-feature test suite (12 tests):

```bash
pytest -v
```

Run the optional ONNX export parity & CPU benchmark (`pip install onnx onnxruntime`):

```bash
python scripts/benchmark_onnx.py
```

---

## Bonus Features Implemented

### Fully implemented and tested
1. **Road Health Map (`backend/severity.py`, `GET /api/map/road-health`, `frontend/js/dashboard.js`)**:
   - Computes and stores **estimated visual severity** (`estimated_severity_score` 0–100, `estimated_severity_level`, `severity_is_estimated=True`, `severity_coverage_pct`, and `severity_basis`) using the heuristic formula `clamp(base_class + min(coverage% * 2.5, 40) + min((count - 1) * 6, 15) + conf * 10, 0, 100)` (`base_pothole=35`, `base_crack=20`), explicitly distinguished from physical depth ground truth.
   - Clusters real geotagged SQLite reports within `50 m` (zero fabricated locations) into colour-coded road-health density regions (**Green**: Low, **Yellow**: Moderate, **Orange**: High, **Red**: Very High) with filters for `Potholes`, `Cracks`, `All Damage`, `Estimated Severity`, `Report Status`, and `Date`, plus toggleable `Health Zones` and `Reports` layers and detailed popups.
2. **Automatic Face & Number-Plate Privacy Blurring (`backend/privacy.py`, `backend/assets/`)**:
   - Performs 100% local anonymization (zero external APIs) before images are saved to `data/uploads/` or served at `/media/*`, preserving exact image dimensions and keeping YOLOv8 pothole/crack segmentation functional.
   - **Face detection**: OpenCV `FaceDetectorYN` with YuNet (`face_detection_yunet_2023mar.onnx`, Apache-2.0, `0.22 MB`; measured `22.1 ms` CPU).
   - **Number-plate detection**: `yolo-v9-t-384-license-plates-end2end.onnx` (`ankandrew/open-image-models`, MIT, `7.41 MB`, `onnxruntime`; measured `19.1 ms` CPU, `0.843` confidence on real car plate `fast-alpr/assets/test_image.png`, `0.428` on synthetic plate).
   - **Strict Fail-Safe**: If `privacy_blur=True` and any detector fails (`PrivacyProcessingError`), FastAPI rejects the upload (**HTTP 503**) before storing or exposing any unblurred image. *Limitation: small, distant, heavily angled, two-line regional, or motion-blurred plates/faces can still be missed (`0` detections on wide `alpr_result.webp`).*
3. **Offline Reporting & Automatic Synchronization (`frontend/manifest.json`, `frontend/sw.js`, `frontend/js/offline_db.js`)**:
   - Service Worker caches the frontend app shell for offline launch after initial load.
   - Stores pending offline reports (image `Blob`, damage hint, GPS coordinates or `awaiting_location`, accuracy, timestamp, notes, and UUID `client_report_id` idempotency key) in **IndexedDB**.
   - Enforces a `UNIQUE` SQLite constraint (`ix_reports_client_report_id`) and catches `IntegrityError` races atomically so concurrent retries return the existing report without duplicate DB rows or media files.
   - Distinguishes `Pending Sync`, `Synced`, and `Failed` states with pending count badge, automatic synchronization on `online`/reopen (plus Background Sync fallback), and manual **Sync Now / Retry**.
4. **Mobile Dashboard Responsiveness**:
   - Verified across Desktop (`1280×800`), Tablet (`768×1024`), and Mobile (`375×812`) viewports with zero page-level horizontal overflow, `>= 44px` mobile touch targets, responsive map height, and touch-friendly card layouts.

### Partially implemented or experimental
1. **ONNX Export & Server-Side CPU Benchmark (`models/best_baseline.onnx`, `scripts/benchmark_onnx.py`)**:
   - Exported a separate FP32 `models/best_baseline.onnx` (`45.15 MB`, opset `18`, input `[1, 3, 640, 640]`, outputs `[1, 38, 8400]` and `[1, 32, 160, 160]`) while keeping `models/best_baseline.pt` (`22.74 MB`, SHA-256 `83ec49acd1088eed2fa7ca2795376d0c84c19ba599858f6192c3becaf26b9155`) completely unmodified.
   - Verified `onnxruntime 1.31.0` (`CPUExecutionProvider`) execution across **6 identical test images** (`4` real captured road photos + `1` validation tile + `1` synthetic road; `5` pothole-positive frames + `1` negative frame): **exact prediction parity** across classes, confidences, bounding boxes, and segmentation masks (`max_conf_diff = 0.00000`, `min_box_iou = 1.0000`, `min_mask_iou = 1.0000`, `max_mask_area_diff = 0px`; note: none of the 6 test images contained a `crack` prediction).
   - **10-Run Warmed Server CPU Latency (`Intel Core i5-12450H`, 12 logical cores, `imgsz=640`)**: ONNX Runtime avg **147.7 ms (6.77 FPS)** vs PyTorch avg **349.5 ms (2.86 FPS)**.
   - **Server-Side ONNX vs Mobile On-Device Inference**: This benchmark reflects **server-side / laptop CPU execution via Python `onnxruntime` only**. Browser/mobile on-device inference (`onnxruntime-web` WASM or native mobile runner) was **not** implemented or tested on a phone; the PWA streams captured JPEG frames to the FastAPI backend for server-side inference.

### Not implemented, with reason
1. **TFLite Conversion & Native On-Phone Inference**:
   - Not converted or tested because `tensorflow` / `onnx2tf` are not included in the project environment and adding TensorFlow would substantially bloat the Docker deployment image without a verified mobile native wrapper.

---

## 19. Limitations

- **Field & Cloud Verification Disclosure**: **Physical 500-metre continuous road testing and production cloud reliability have not yet been verified.** Real-world continuous driving/walking endurance, outdoor GPS drift under tree/building cover, and sustained Render free-tier uptime/cold-start behavior require dedicated field evaluation.
- **Crack Recall**: Fine hairline cracks (`0.431` test recall) are more sensitive to lighting, shadow, and motion blur than potholes (`0.880` test recall).
- **Ephemeral Cloud Storage**: Without a Render Persistent Disk mounted (configured via `BERAM_DATA_DIR`), SQLite data and uploaded images inside the container reset on service redeploy.
- **CPU Inference Speed**: Local ASGI throughput measured **9.44 FPS** (`106.0 ms` avg) on 480×360 frames on CPU, whereas live mobile FPS over cellular/cloud networks depends on uplink bandwidth and server CPU tier.

---

## 20. Future Improvements

- Collect additional diverse crack imagery (wet roads, tar seams, low-light) and evaluate larger/newer segmentation backbones.
- Add persistent managed object storage (S3/R2) and PostgreSQL/PostGIS for production multi-inspector deployments.
- Export weights to ONNX/TensorRT or GPU-backed inference endpoints for higher real-time throughput.
- Add camera-calibrated physical area and severity estimation.

---

## 21. Dataset Acknowledgements & References

1. **Roboflow Pothole Image Segmentation Dataset**: https://universe.roboflow.com/project-uyrxf/pothole-image-segmentation-hmej6/dataset/1 — **CC BY 4.0**
2. **DeepCrack**: Liu, Y., Yao, J., Lu, X., Xie, R., & Li, L. (2019). *DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation*. **Neurocomputing**, 338, 139–153. DOI: https://doi.org/10.1016/j.neucom.2019.01.036
