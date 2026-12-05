"""FastAPI application entrypoint for BeRAM Road Damage Detection System."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, selectinload

from backend.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    FRONTEND_DIR,
    MAX_IMAGE_UPLOAD_BYTES,
    MODEL_BASELINE_METRICS,
    MODEL_PATH,
    UPLOADS_DIR,
)
from backend.database import get_db, init_db
from backend.inference import RoadDamageSegmenter
from backend.models import DamageReport, Detection
from backend.schemas import (
    DashboardStatsResponse,
    DetectionOut,
    HealthResponse,
    PredictResponse,
    ReportListResponse,
    ReportOut,
)

segmenter = RoadDamageSegmenter(model_path=MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and load the trained YOLOv8 segmentation model."""
    init_db()
    segmenter.load()
    yield


app = FastAPI(
    title="BeRAM Road Damage Detection System",
    description="YOLOv8 road damage segmentation (pothole & crack) with live mobile capture, GPS reporting, and interactive dashboard.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve saved report images and frontend static assets.
app.mount("/media", StaticFiles(directory=str(UPLOADS_DIR)), name="media")
if (FRONTEND_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="frontend-css")
if (FRONTEND_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="frontend-js")


async def _read_validated_upload(file: UploadFile) -> bytes:
    """Read uploaded image bytes and enforce file size limits."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum upload size of {MAX_IMAGE_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return raw_bytes


def _serialize_report(report: DamageReport) -> ReportOut:
    """Convert a DamageReport ORM instance into its API schema."""
    detections = [
        DetectionOut(
            class_id=det.class_id,
            class_name=det.class_name,
            confidence=det.confidence,
            bbox=json.loads(det.bbox_json),
            mask_polygon=json.loads(det.mask_polygon_json),
            mask_area_px=det.mask_area_px,
            mask_coverage_pct=det.mask_coverage_pct,
        )
        for det in report.detections
    ]
    return ReportOut(
        id=report.id,
        created_at=report.created_at,
        latitude=report.latitude,
        longitude=report.longitude,
        location_source=report.location_source,
        notes=report.notes,
        confidence_threshold=report.confidence_threshold,
        image_width=report.image_width,
        image_height=report.image_height,
        original_image_url=f"/media/{report.original_image_filename}",
        annotated_image_url=f"/media/{report.annotated_image_filename}",
        total_detections=report.total_detections,
        pothole_count=report.pothole_count,
        crack_count=report.crack_count,
        detections=detections,
    )


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the mobile-first web application."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse, tags=["System"])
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
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_road_damage(
    file: UploadFile = File(..., description="Road surface image (JPEG, PNG, WEBP)"),
    conf: float = Query(DEFAULT_CONF_THRESHOLD, ge=0.05, le=0.95),
    iou: float = Query(DEFAULT_IOU_THRESHOLD, ge=0.1, le=0.95),
) -> PredictResponse:
    """Run YOLOv8 segmentation on a road image and return masks, counts, and annotated preview."""
    raw_bytes = await _read_validated_upload(file)
    try:
        result = segmenter.predict(raw_bytes=raw_bytes, conf=conf, iou=iou)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return PredictResponse(
        image_width=result.image_width,
        image_height=result.image_height,
        confidence_threshold=result.confidence_threshold,
        inference_time_ms=result.inference_time_ms,
        total_detections=result.total_detections,
        pothole_count=result.pothole_count,
        crack_count=result.crack_count,
        detections=result.detections,
        annotated_image_base64=result.annotated_image_base64,
    )


@app.post("/reports", response_model=ReportOut, status_code=201, tags=["Reports"])
async def create_report(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None, ge=-90.0, le=90.0),
    longitude: float | None = Form(default=None, ge=-180.0, le=180.0),
    location_source: str = Form(default="none"),
    notes: str | None = Form(default=None, max_length=500),
    conf: float = Form(default=DEFAULT_CONF_THRESHOLD, ge=0.05, le=0.95),
    iou: float = Form(default=DEFAULT_IOU_THRESHOLD, ge=0.1, le=0.95),
    db: Session = Depends(get_db),
) -> ReportOut:
    """Run segmentation on a submitted road image, persist media, and save report + coordinates to SQLite."""
    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Both latitude and longitude must be provided together.",
        )

    clean_source = location_source.strip().lower()
    if clean_source not in {"gps", "manual", "none"}:
        clean_source = "gps" if latitude is not None else "none"
    if latitude is None:
        clean_source = "none"

    raw_bytes = await _read_validated_upload(file)
    try:
        result = segmenter.predict(raw_bytes=raw_bytes, conf=conf, iou=iou)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    stem = uuid.uuid4().hex
    original_filename = f"{stem}_orig.jpg"
    annotated_filename = f"{stem}_seg.jpg"

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / original_filename).write_bytes(result.original_jpeg_bytes)
    (UPLOADS_DIR / annotated_filename).write_bytes(result.annotated_jpeg_bytes)

    cleaned_notes = notes.strip() if notes and notes.strip() else None

    report = DamageReport(
        latitude=latitude,
        longitude=longitude,
        location_source=clean_source,
        notes=cleaned_notes,
        confidence_threshold=result.confidence_threshold,
        image_width=result.image_width,
        image_height=result.image_height,
        original_image_filename=original_filename,
        annotated_image_filename=annotated_filename,
        total_detections=result.total_detections,
        pothole_count=result.pothole_count,
        crack_count=result.crack_count,
    )

    for det in result.detections:
        report.detections.append(
            Detection(
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox_json=json.dumps(det.bbox),
                mask_polygon_json=json.dumps(det.mask_polygon),
                mask_area_px=det.mask_area_px,
                mask_coverage_pct=det.mask_coverage_pct,
            )
        )

    db.add(report)
    db.commit()
    db.refresh(report)
    return _serialize_report(report)


def _damage_type_filters(
    damage_type: Literal["all", "pothole", "crack", "any_damage", "no_damage"],
) -> list:
    """Return SQLAlchemy filter clauses corresponding to the requested damage_type filter."""
    if damage_type == "pothole":
        return [DamageReport.pothole_count > 0]
    if damage_type == "crack":
        return [DamageReport.crack_count > 0]
    if damage_type == "any_damage":
        return [DamageReport.total_detections > 0]
    if damage_type == "no_damage":
        return [DamageReport.total_detections == 0]
    return []


@app.get("/reports", response_model=ReportListResponse, tags=["Reports"])
def list_reports(
    damage_type: Literal["all", "pothole", "crack", "any_damage", "no_damage"] = Query("all"),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> ReportListResponse:
    """List saved road damage reports with optional damage-type filtering."""
    filters = _damage_type_filters(damage_type)
    stmt = (
        select(DamageReport)
        .options(selectinload(DamageReport.detections))
        .where(*filters)
        .order_by(DamageReport.created_at.desc(), DamageReport.id.desc())
        .limit(limit)
    )
    reports = db.scalars(stmt).all()
    serialized = [_serialize_report(r) for r in reports]
    return ReportListResponse(count=len(serialized), reports=serialized)


@app.get("/reports/{report_id}", response_model=ReportOut, tags=["Reports"])
def get_report(report_id: int, db: Session = Depends(get_db)) -> ReportOut:
    """Fetch a single damage report by ID."""
    stmt = (
        select(DamageReport)
        .options(selectinload(DamageReport.detections))
        .where(DamageReport.id == report_id)
    )
    report = db.scalars(stmt).first()
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return _serialize_report(report)


@app.delete("/reports/{report_id}", status_code=204, tags=["Reports"])
def delete_report(report_id: int, db: Session = Depends(get_db)) -> None:
    """Delete a saved damage report and its stored images."""
    report = db.get(DamageReport, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    orig_path: Path = UPLOADS_DIR / report.original_image_filename
    ann_path: Path = UPLOADS_DIR / report.annotated_image_filename

    db.delete(report)
    db.commit()

    for file_path in (orig_path, ann_path):
        if file_path.exists():
            file_path.unlink(missing_ok=True)


@app.get("/stats", response_model=DashboardStatsResponse, tags=["Dashboard"])
def get_dashboard_stats(
    damage_type: Literal["all", "pothole", "crack", "any_damage", "no_damage"] = Query("all"),
    db: Session = Depends(get_db),
) -> DashboardStatsResponse:
    """Return aggregated counts for reports, potholes, cracks, and geotagged submissions."""
    filters = _damage_type_filters(damage_type)

    total_reports = db.scalar(select(func.count(DamageReport.id)).where(*filters)) or 0
    reports_with_damage = (
        db.scalar(
            select(func.count(DamageReport.id)).where(
                *filters, DamageReport.total_detections > 0
            )
        )
        or 0
    )
    geotagged_reports = (
        db.scalar(
            select(func.count(DamageReport.id)).where(
                *filters,
                DamageReport.latitude.is_not(None),
                DamageReport.longitude.is_not(None),
            )
        )
        or 0
    )
    total_detections = (
        db.scalar(select(func.coalesce(func.sum(DamageReport.total_detections), 0)).where(*filters))
        or 0
    )
    pothole_count = (
        db.scalar(select(func.coalesce(func.sum(DamageReport.pothole_count), 0)).where(*filters))
        or 0
    )
    crack_count = (
        db.scalar(select(func.coalesce(func.sum(DamageReport.crack_count), 0)).where(*filters))
        or 0
    )

    return DashboardStatsResponse(
        total_reports=int(total_reports),
        reports_with_damage=int(reports_with_damage),
        geotagged_reports=int(geotagged_reports),
        total_detections=int(total_detections),
        pothole_count=int(pothole_count),
        crack_count=int(crack_count),
    )
