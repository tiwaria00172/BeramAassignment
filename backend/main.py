"""FastAPI application entrypoint for BeRAM Real-Time Road Damage Detection System."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_DUPLICATE_RADIUS_M,
    DEFAULT_DUPLICATE_WINDOW_S,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_LIVE_IMGSZ,
    DEFAULT_PREDICT_IMGSZ,
    FRONTEND_DIR,
    MAX_IMAGE_UPLOAD_BYTES,
    MODEL_BASELINE_METRICS,
    MODEL_PATH,
    UPLOADS_DIR,
)
from backend.database import get_db, init_db
from backend.inference import InferenceResult, RoadDamageSegmenter
from backend.privacy import PrivacyProcessingError, privacy_protector
from backend.repository import (
    create_report_record,
    delete_report_record,
    find_by_client_report_id,
    get_analytics_summary,
    get_damage_distribution,
    get_report_by_id,
    get_road_health_map_data,
    query_reports,
    register_or_update_live_report,
    serialize_report,
    update_report_record,
)
from backend.schemas import (
    AnalyticsSummaryResponse,
    DamageDistributionResponse,
    HealthResponse,
    LiveRegisterResponse,
    ModelInfoResponse,
    PredictResponse,
    ReportListResponse,
    ReportOut,
    ReportUpdateRequest,
    RoadHealthMapResponse,
)
from backend.severity import estimate_visual_severity

segmenter = RoadDamageSegmenter(model_path=MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema, privacy models, and YOLOv8 segmentation model."""
    init_db()
    privacy_protector.warmup()
    segmenter.load()
    yield


app = FastAPI(
    title="BeRAM Road Damage Detection & Auto-Reporting API",
    description=(
        "Real-time YOLOv8 road damage segmentation (pothole & crack) with live tracking, "
        "automatic GPS-tagged registration, duplicate prevention, and admin dashboard."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(UPLOADS_DIR)), name="media")
if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="frontend-css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="frontend-js")


async def _read_validated_upload(file: UploadFile) -> bytes:
    """Read uploaded image bytes and enforce non-empty and max-size constraints."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum upload size of {MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return raw_bytes


def _validate_coordinates(
    latitude: float | None,
    longitude: float | None,
    location_source: str,
) -> str:
    """Validate paired coordinates and normalize location_source."""
    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Both latitude and longitude must be provided together.",
        )
    if latitude is None:
        return "none"
    clean_source = location_source.strip().lower()
    return clean_source if clean_source in {"gps", "manual"} else "gps"


def _run_segmentation(
    raw_bytes: bytes,
    conf: float,
    iou: float,
    imgsz: int,
    render_annotated: bool,
    encode_original: bool,
    apply_privacy_blur: bool = False,
) -> InferenceResult:
    """Execute model inference and translate errors into clean HTTP exceptions."""
    try:
        return segmenter.predict(
            raw_bytes=raw_bytes,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            render_annotated=render_annotated,
            encode_original=encode_original,
            apply_privacy_blur=apply_privacy_blur,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PrivacyProcessingError as exc:
        raise HTTPException(
            status_code=503,
            detail="Privacy processing failed; upload rejected so no unblurred image was saved.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _persist_report_media(result: InferenceResult) -> tuple[str, str]:
    """Write original and mask-annotated JPEG files to UPLOADS_DIR and return filenames."""
    if result.original_jpeg_bytes is None or result.annotated_jpeg_bytes is None:
        raise HTTPException(status_code=500, detail="Missing image buffers for persistence.")
    stem = uuid.uuid4().hex
    original_filename = f"{stem}_orig.jpg"
    annotated_filename = f"{stem}_seg.jpg"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / original_filename).write_bytes(result.original_jpeg_bytes)
    (UPLOADS_DIR / annotated_filename).write_bytes(result.annotated_jpeg_bytes)
    return original_filename, annotated_filename


def _to_predict_response(result: InferenceResult) -> PredictResponse:
    """Convert InferenceResult to PredictResponse."""
    primary_type = (
        max(result.detections, key=lambda d: d.confidence).class_name.lower()
        if result.detections
        else "none"
    )
    top_conf = max((d.confidence for d in result.detections), default=0.0)
    sev = estimate_visual_severity(
        damage_type=primary_type,
        detections=result.detections,
        confidence=top_conf,
        total_detections=result.total_detections,
    )
    return PredictResponse(
        image_width=result.image_width,
        image_height=result.image_height,
        confidence_threshold=result.confidence_threshold,
        inference_time_ms=result.inference_time_ms,
        total_detections=result.total_detections,
        pothole_count=result.pothole_count,
        crack_count=result.crack_count,
        estimated_severity_score=sev.score,
        estimated_severity_level=sev.level,
        severity_is_estimated=True,
        severity_coverage_pct=sev.total_coverage_pct,
        severity_basis=sev.basis,
        privacy_applied=result.privacy_applied,
        faces_blurred=result.faces_blurred,
        plates_blurred=result.plates_blurred,
        privacy_note=result.privacy_note,
        detections=result.detections,
        annotated_image_base64=result.annotated_image_base64,
    )


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the mobile-first monitoring web application."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/manifest.json", include_in_schema=False)
async def serve_manifest() -> FileResponse:
    """Serve the PWA web app manifest."""
    manifest_path = FRONTEND_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="manifest.json not found.")
    return FileResponse(manifest_path, media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
async def serve_service_worker() -> FileResponse:
    """Serve the root-scoped PWA service worker."""
    sw_path = FRONTEND_DIR / "sw.js"
    if not sw_path.exists():
        raise HTTPException(status_code=404, detail="sw.js not found.")
    return FileResponse(
        sw_path,
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


# ---------------------------------------------------------------------------
# Model & System Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse, tags=["Model"])
@app.get("/health", response_model=HealthResponse, include_in_schema=False)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify model load state, class metadata, and SQLite connectivity."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    status: Literal["ok", "degraded"] = "ok" if (segmenter.is_loaded and db_ok) else "degraded"
    return HealthResponse(
        status=status,
        model_loaded=segmenter.is_loaded,
        model_path=str(MODEL_PATH.relative_to(MODEL_PATH.parent.parent)),
        model_task=segmenter.task,
        classes=segmenter.classes,
        baseline_metrics=MODEL_BASELINE_METRICS,
        database_ok=db_ok,
        privacy_detectors_loaded=privacy_protector.is_ready,
    )


@app.get("/api/model-info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info() -> ModelInfoResponse:
    """Return model configuration, class mapping, and independent test evaluation metrics."""
    return ModelInfoResponse(
        model_name="YOLOv8s-seg (best_baseline.pt)",
        model_path=str(MODEL_PATH.relative_to(MODEL_PATH.parent.parent)),
        task=segmenter.task,
        classes=segmenter.classes,
        baseline_metrics=MODEL_BASELINE_METRICS,
        default_conf_threshold=DEFAULT_CONF_THRESHOLD,
        default_live_imgsz=DEFAULT_LIVE_IMGSZ,
        default_predict_imgsz=DEFAULT_PREDICT_IMGSZ,
    )


@app.post("/api/predict", response_model=PredictResponse, tags=["Model"])
async def predict_road_damage(
    file: UploadFile = File(..., description="Road surface image (JPEG, PNG, WEBP)"),
    conf: float = Query(DEFAULT_CONF_THRESHOLD, ge=0.05, le=0.95),
    iou: float = Query(DEFAULT_IOU_THRESHOLD, ge=0.1, le=0.95),
    imgsz: int = Query(DEFAULT_PREDICT_IMGSZ, ge=320, le=1280),
    privacy_blur: bool = Query(True, description="Blur detected faces and number plates locally"),
) -> PredictResponse:
    """Run full YOLOv8 segmentation and return masks, counts, and annotated base64 image."""
    raw_bytes = await _read_validated_upload(file)
    result = _run_segmentation(
        raw_bytes=raw_bytes,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        render_annotated=True,
        encode_original=False,
        apply_privacy_blur=privacy_blur,
    )
    return _to_predict_response(result)


# ---------------------------------------------------------------------------
# Live Scanning & Automatic Registration Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/live/detect", response_model=PredictResponse, tags=["Live Scanning"])
async def live_detect_frame(
    file: UploadFile = File(..., description="Video frame snapshot from live camera"),
    conf: float = Query(DEFAULT_CONF_THRESHOLD, ge=0.05, le=0.95),
    iou: float = Query(DEFAULT_IOU_THRESHOLD, ge=0.1, le=0.95),
    imgsz: int = Query(DEFAULT_LIVE_IMGSZ, ge=320, le=960),
    render_annotated: bool = Query(False),
) -> PredictResponse:
    """
    Low-latency live camera frame segmentation.

    By default omits server-side JPEG mask encoding (`render_annotated=false`) so the mobile client
    can draw polygons directly onto the video overlay canvas at maximum FPS.
    """
    raw_bytes = await _read_validated_upload(file)
    result = _run_segmentation(
        raw_bytes=raw_bytes,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        render_annotated=render_annotated,
        encode_original=False,
    )
    return _to_predict_response(result)


@app.post("/api/live/register", response_model=LiveRegisterResponse, status_code=201, tags=["Live Scanning"])
async def live_register_damage(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None, ge=-90.0, le=90.0),
    longitude: float | None = Form(default=None, ge=-180.0, le=180.0),
    gps_accuracy_m: float | None = Form(default=None, ge=0.0),
    location_source: str = Form(default="none"),
    track_key: str | None = Form(default=None, max_length=128),
    damage_type: str | None = Form(default=None, max_length=32),
    notes: str | None = Form(default=None, max_length=500),
    conf: float = Form(default=DEFAULT_CONF_THRESHOLD, ge=0.05, le=0.95),
    iou: float = Form(default=DEFAULT_IOU_THRESHOLD, ge=0.1, le=0.95),
    duplicate_radius_m: float = Form(default=DEFAULT_DUPLICATE_RADIUS_M, ge=1.0, le=500.0),
    duplicate_window_s: float = Form(default=DEFAULT_DUPLICATE_WINDOW_S, ge=5.0, le=3600.0),
    privacy_blur: bool = Form(default=True),
    db: Session = Depends(get_db),
) -> LiveRegisterResponse:
    """
    Automatically register a confirmed live road damage detection or update an existing duplicate.
    """
    clean_source = _validate_coordinates(latitude, longitude, location_source)
    raw_bytes = await _read_validated_upload(file)
    result = _run_segmentation(
        raw_bytes=raw_bytes,
        conf=conf,
        iou=iou,
        imgsz=DEFAULT_PREDICT_IMGSZ,
        render_annotated=True,
        encode_original=True,
        apply_privacy_blur=privacy_blur,
    )

    if result.total_detections == 0:
        raise HTTPException(
            status_code=400,
            detail="No road damage detected in the submitted frame above the confidence threshold.",
        )

    orig_name, ann_name = _persist_report_media(result)
    action, reason, report = register_or_update_live_report(
        db=db,
        result=result,
        original_filename=orig_name,
        annotated_filename=ann_name,
        latitude=latitude,
        longitude=longitude,
        gps_accuracy_m=gps_accuracy_m,
        location_source=clean_source,
        track_key=track_key.strip() if track_key and track_key.strip() else None,
        preferred_damage_type=damage_type,
        notes=notes,
        duplicate_radius_m=duplicate_radius_m,
        duplicate_window_s=duplicate_window_s,
    )

    # Clean up redundant media files if we only incremented an existing report's count.
    if action == "updated_existing":
        for fn in (orig_name, ann_name):
            (UPLOADS_DIR / fn).unlink(missing_ok=True)

    return LiveRegisterResponse(
        action=action,
        duplicate_prevented=(action == "updated_existing"),
        reason=reason,
        report=serialize_report(report),
    )


# ---------------------------------------------------------------------------
# Damage Reports CRUD & Admin Management
# ---------------------------------------------------------------------------


@app.post("/api/reports", response_model=ReportOut, status_code=201, tags=["Reports"])
async def create_manual_report(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None, ge=-90.0, le=90.0),
    longitude: float | None = Form(default=None, ge=-180.0, le=180.0),
    gps_accuracy_m: float | None = Form(default=None, ge=0.0),
    location_source: str = Form(default="none"),
    notes: str | None = Form(default=None, max_length=500),
    conf: float = Form(default=DEFAULT_CONF_THRESHOLD, ge=0.05, le=0.95),
    iou: float = Form(default=DEFAULT_IOU_THRESHOLD, ge=0.1, le=0.95),
    privacy_blur: bool = Form(default=True),
    client_report_id: str | None = Form(default=None, max_length=128),
    source: Literal["manual_upload", "offline_sync"] = Form(default="manual_upload"),
    preferred_damage_type: str | None = Form(default=None, max_length=32),
    db: Session = Depends(get_db),
) -> ReportOut:
    """Create a road damage report from manual upload or idempotent offline sync."""
    clean_source = _validate_coordinates(latitude, longitude, location_source)
    existing = find_by_client_report_id(db, client_report_id)
    if existing is not None:
        return serialize_report(existing)

    raw_bytes = await _read_validated_upload(file)
    result = _run_segmentation(
        raw_bytes=raw_bytes,
        conf=conf,
        iou=iou,
        imgsz=DEFAULT_PREDICT_IMGSZ,
        render_annotated=True,
        encode_original=True,
        apply_privacy_blur=privacy_blur,
    )

    orig_name, ann_name = _persist_report_media(result)
    report, idempotent_hit = create_report_record(
        db=db,
        result=result,
        original_filename=orig_name,
        annotated_filename=ann_name,
        latitude=latitude,
        longitude=longitude,
        gps_accuracy_m=gps_accuracy_m,
        location_source=clean_source,
        source=source,
        notes=notes,
        preferred_damage_type=preferred_damage_type,
        client_report_id=client_report_id,
    )
    if idempotent_hit:
        for fn in (orig_name, ann_name):
            (UPLOADS_DIR / fn).unlink(missing_ok=True)
    return serialize_report(report)


@app.get("/api/reports", response_model=ReportListResponse, tags=["Reports"])
def list_reports(
    damage_type: Literal["all", "pothole", "crack", "any_damage", "no_damage"] = Query("all"),
    status: str = Query("all"),
    severity: str = Query("all"),
    source: str = Query("all"),
    location_status: str = Query("all"),
    q: str | None = Query(default=None),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    sort_by: Literal["created_at", "confidence", "observation_count", "id"] = Query("created_at"),
    sort_dir: Literal["asc", "desc"] = Query("desc"),
    limit: int = Query(200, ge=1, le=500),
    db: Session = Depends(get_db),
) -> ReportListResponse:
    """List road damage reports with filtering, search, and sorting."""
    reports = query_reports(
        db=db,
        damage_type=damage_type,
        status=status,
        severity=severity,
        source=source,
        location_status=location_status,
        search=q,
        date_from=date_from,
        date_to=date_to,
        sort_by=sort_by,
        sort_dir=sort_dir,
        limit=limit,
    )
    serialized = [serialize_report(r) for r in reports]
    return ReportListResponse(count=len(serialized), reports=serialized)


@app.get("/api/reports/{report_id}", response_model=ReportOut, tags=["Reports"])
def get_report(report_id: int, db: Session = Depends(get_db)) -> ReportOut:
    """Fetch a single damage report by ID."""
    report = get_report_by_id(db, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return serialize_report(report)


@app.patch("/api/reports/{report_id}", response_model=ReportOut, tags=["Reports"])
def update_report(
    report_id: int,
    payload: ReportUpdateRequest,
    db: Session = Depends(get_db),
) -> ReportOut:
    """Update admin status, notes, or coordinates for an existing report."""
    if (payload.latitude is None) != (payload.longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Both latitude and longitude must be provided together.",
        )
    report = get_report_by_id(db, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    updated = update_report_record(db, report, payload)
    return serialize_report(updated)


@app.delete("/api/reports/{report_id}", status_code=204, tags=["Reports"])
def delete_report(report_id: int, db: Session = Depends(get_db)) -> None:
    """Delete a saved damage report and clean up its media files."""
    report = get_report_by_id(db, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    orig_name, ann_name = delete_report_record(db, report)
    for file_name in (orig_name, ann_name):
        file_path: Path = UPLOADS_DIR / file_name
        file_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Analytics Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/analytics/summary", response_model=AnalyticsSummaryResponse, tags=["Analytics"])
def analytics_summary(db: Session = Depends(get_db)) -> AnalyticsSummaryResponse:
    """Return overview KPIs, status breakdown counts, and recent reports."""
    return get_analytics_summary(db)


@app.get(
    "/api/analytics/damage-distribution",
    response_model=DamageDistributionResponse,
    tags=["Analytics"],
)
def analytics_damage_distribution(db: Session = Depends(get_db)) -> DamageDistributionResponse:
    """Return distribution counts by damage class, review status, source, and date."""
    return get_damage_distribution(db)


@app.get(
    "/api/map/road-health",
    response_model=RoadHealthMapResponse,
    tags=["Map"],
)
def road_health_map(
    damage_type: Literal["all", "pothole", "crack", "any_damage", "no_damage"] = Query("all"),
    status: str = Query("all"),
    severity: str = Query("all"),
    date_from: datetime | None = Query(default=None),
    date_to: datetime | None = Query(default=None),
    cluster_radius_m: float = Query(50.0, ge=10.0, le=500.0),
    db: Session = Depends(get_db),
) -> RoadHealthMapResponse:
    """Return road-health density clusters and geotagged markers using stored reports only."""
    return get_road_health_map_data(
        db=db,
        damage_type=damage_type,
        status=status,
        severity=severity,
        date_from=date_from,
        date_to=date_to,
        cluster_radius_m=cluster_radius_m,
    )
