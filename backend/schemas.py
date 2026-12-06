"""Pydantic request and response schemas for BeRAM API endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

ReportStatusType = Literal["Pending Review", "Verified", "Resolved", "Rejected"]
ReportSourceType = Literal["live_camera", "manual_upload"]
LocationStatusType = Literal["captured", "awaiting_location"]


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
    """Response payload returned by POST /api/predict and POST /api/live/detect."""

    image_width: int
    image_height: int
    confidence_threshold: float
    inference_time_ms: float
    total_detections: int
    pothole_count: int
    crack_count: int
    estimated_severity_score: float = 0.0
    estimated_severity_level: str = "None"
    severity_is_estimated: bool = True
    severity_coverage_pct: float = 0.0
    severity_basis: str | None = None
    privacy_applied: bool = False
    faces_blurred: int = 0
    plates_blurred: int = 0
    privacy_note: str | None = None
    detections: list[DetectionOut]
    annotated_image_base64: str | None = None


class HealthResponse(BaseModel):
    """Response payload returned by GET /api/health."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_path: str
    model_task: str | None = None
    classes: dict[int, str] = Field(default_factory=dict)
    baseline_metrics: dict[str, float | str]
    database_ok: bool
    privacy_detectors_loaded: bool = False


class ModelInfoResponse(BaseModel):
    """Detailed model metadata returned by GET /api/model-info."""

    model_name: str
    model_path: str
    task: str | None
    classes: dict[int, str]
    baseline_metrics: dict[str, float | str]
    default_conf_threshold: float
    default_live_imgsz: int
    default_predict_imgsz: int


class ReportOut(BaseModel):
    """Serialized road damage report including tracking, status, and segmentation detections."""

    id: int
    created_at: datetime
    last_observed_at: datetime
    damage_type: str
    confidence: float
    latitude: float | None
    longitude: float | None
    gps_accuracy_m: float | None
    location_source: str
    location_status: str
    status: str
    source: str
    observation_count: int
    track_key: str | None
    notes: str | None
    confidence_threshold: float
    image_width: int
    image_height: int
    original_image_url: str
    annotated_image_url: str
    total_detections: int
    pothole_count: int
    crack_count: int
    estimated_severity_score: float = 0.0
    estimated_severity_level: str = "None"
    severity_is_estimated: bool = True
    severity_coverage_pct: float = 0.0
    severity_basis: str | None = None
    privacy_applied: bool = False
    faces_blurred: int = 0
    plates_blurred: int = 0
    privacy_note: str | None = None
    client_report_id: str | None = None
    detections: list[DetectionOut]


class RoadHealthClusterOut(BaseModel):
    """Spatial road-health density region derived from real geotagged reports."""

    cluster_id: int
    latitude: float
    longitude: float
    radius_m: float
    report_count: int
    total_observations: int
    pothole_count: int
    crack_count: int
    avg_severity_score: float
    max_severity_level: str
    density_level: str
    health_color: Literal["green", "yellow", "orange", "red"]
    report_ids: list[int]
    latest_report_at: datetime


class RoadHealthMapResponse(BaseModel):
    """Response returned by GET /api/map/road-health."""

    total_reports: int
    geotagged_reports: int
    awaiting_location_count: int
    clusters: list[RoadHealthClusterOut]
    reports: list[ReportOut]


class LiveRegisterResponse(BaseModel):
    """Response returned by POST /api/live/register indicating create vs duplicate update."""

    action: Literal["created", "updated_existing"]
    duplicate_prevented: bool
    reason: str
    report: ReportOut


class ReportUpdateRequest(BaseModel):
    """Admin payload for PATCH /api/reports/{report_id}."""

    status: ReportStatusType | None = None
    notes: str | None = Field(default=None, max_length=500)
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)


class ReportListResponse(BaseModel):
    """Filtered list of road damage reports."""

    count: int
    reports: list[ReportOut]


class AnalyticsSummaryResponse(BaseModel):
    """Summary counts for Overview & Dashboard KPIs."""

    total_reports: int
    unique_potholes: int
    unique_cracks: int
    total_pothole_detections: int
    total_crack_detections: int
    pending_review_count: int
    verified_count: int
    resolved_count: int
    rejected_count: int
    awaiting_location_count: int
    geotagged_reports: int
    recent_reports: list[ReportOut]


class DistributionItem(BaseModel):
    """Key-value count bucket for analytics charts."""

    label: str
    count: int


class DamageDistributionResponse(BaseModel):
    """Aggregated distributions returned by GET /api/analytics/damage-distribution."""

    by_damage_type: list[DistributionItem]
    by_status: list[DistributionItem]
    by_source: list[DistributionItem]
    by_date: list[DistributionItem]
