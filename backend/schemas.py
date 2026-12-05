"""Pydantic request and response schemas for BeRAM API endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    """Single YOLOv8 segmentation prediction instance."""

    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[float] = Field(..., description="[x1, y1, x2, y2] in pixel coordinates")
    mask_polygon: list[list[float]] = Field(
        default_factory=list,
        description="Polygon vertices [[x, y], ...] in image pixel coordinates",
    )
    mask_area_px: float = Field(..., ge=0.0)
    mask_coverage_pct: float = Field(..., ge=0.0, le=100.0)


class PredictResponse(BaseModel):
    """Response payload returned by POST /predict."""

    image_width: int
    image_height: int
    confidence_threshold: float
    inference_time_ms: float
    total_detections: int
    pothole_count: int
    crack_count: int
    detections: list[DetectionOut]
    annotated_image_base64: str


class HealthResponse(BaseModel):
    """Response payload returned by GET /health."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_path: str
    model_task: str | None = None
    classes: dict[int, str] = Field(default_factory=dict)
    baseline_metrics: dict[str, float | str]
    database_ok: bool


class ReportOut(BaseModel):
    """Serialized road damage report including segmentation detections."""

    id: int
    created_at: datetime
    latitude: float | None
    longitude: float | None
    location_source: str
    notes: str | None
    confidence_threshold: float
    image_width: int
    image_height: int
    original_image_url: str
    annotated_image_url: str
    total_detections: int
    pothole_count: int
    crack_count: int
    detections: list[DetectionOut]


class ReportListResponse(BaseModel):
    """Filtered list of road damage reports."""

    count: int
    reports: list[ReportOut]


class DashboardStatsResponse(BaseModel):
    """Aggregated summary metrics for the dashboard."""

    total_reports: int
    reports_with_damage: int
    geotagged_reports: int
    total_detections: int
    pothole_count: int
    crack_count: int
