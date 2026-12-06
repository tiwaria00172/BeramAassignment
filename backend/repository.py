"""Database repository layer separating SQLAlchemy persistence from FastAPI routes."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Literal

from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.config import DEFAULT_DUPLICATE_RADIUS_M, DEFAULT_DUPLICATE_WINDOW_S
from backend.inference import InferenceResult
from backend.models import DamageReport, Detection
from backend.schemas import (
    AnalyticsSummaryResponse,
    DamageDistributionResponse,
    DetectionOut,
    DistributionItem,
    ReportOut,
    ReportUpdateRequest,
    RoadHealthClusterOut,
    RoadHealthMapResponse,
)
from backend.severity import cluster_geotagged_reports, estimate_visual_severity
from backend.tracker import find_duplicate_report


def serialize_report(report: DamageReport) -> ReportOut:
    """Convert a DamageReport ORM instance into its API response model."""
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
    sev_score = report.estimated_severity_score
    sev_level = report.estimated_severity_level
    sev_cov = getattr(report, "severity_coverage_pct", 0.0)
    sev_basis = getattr(report, "severity_basis", None)
    if (sev_level == "None" or sev_score == 0.0 or not sev_basis) and report.total_detections > 0:
        est = estimate_visual_severity(
            damage_type=report.damage_type,
            detections=detections,
            confidence=report.confidence,
            total_detections=report.total_detections,
        )
        sev_score = est.score
        sev_level = est.level
        sev_cov = est.total_coverage_pct
        sev_basis = est.basis

    return ReportOut(
        id=report.id,
        created_at=report.created_at,
        last_observed_at=report.last_observed_at,
        damage_type=report.damage_type,
        confidence=report.confidence,
        latitude=report.latitude,
        longitude=report.longitude,
        gps_accuracy_m=report.gps_accuracy_m,
        location_source=report.location_source,
        location_status=report.location_status,
        status=report.status,
        source=report.source,
        observation_count=report.observation_count,
        track_key=report.track_key,
        notes=report.notes,
        confidence_threshold=report.confidence_threshold,
        image_width=report.image_width,
        image_height=report.image_height,
        original_image_url=f"/media/{report.original_image_filename}",
        annotated_image_url=f"/media/{report.annotated_image_filename}",
        total_detections=report.total_detections,
        pothole_count=report.pothole_count,
        crack_count=report.crack_count,
        estimated_severity_score=sev_score,
        estimated_severity_level=sev_level,
        severity_is_estimated=bool(getattr(report, "severity_is_estimated", True)),
        severity_coverage_pct=float(sev_cov or 0.0),
        severity_basis=sev_basis,
        privacy_applied=bool(report.privacy_applied),
        faces_blurred=int(report.faces_blurred),
        plates_blurred=int(report.plates_blurred),
        privacy_note=report.privacy_note,
        client_report_id=report.client_report_id,
        detections=detections,
    )


def _derive_primary_damage(
    detections: list[DetectionOut],
    preferred_damage_type: str | None = None,
) -> tuple[str, float]:
    """Determine primary damage_type and highest matching confidence for a report."""
    if not detections:
        return "none", 0.0

    if preferred_damage_type:
        matching = [d for d in detections if d.class_name.lower() == preferred_damage_type.lower()]
        if matching:
            best = max(matching, key=lambda d: d.confidence)
            return best.class_name.lower(), best.confidence

    best = max(detections, key=lambda d: d.confidence)
    return best.class_name.lower(), best.confidence


def find_by_client_report_id(db: Session, client_report_id: str | None) -> DamageReport | None:
    """Lookup an existing report by offline idempotency key (`client_report_id`)."""
    if not client_report_id or not client_report_id.strip():
        return None
    stmt = (
        select(DamageReport)
        .options(selectinload(DamageReport.detections))
        .where(DamageReport.client_report_id == client_report_id.strip())
    )
    return db.scalars(stmt).first()


def create_report_record(
    db: Session,
    result: InferenceResult,
    original_filename: str,
    annotated_filename: str,
    latitude: float | None,
    longitude: float | None,
    gps_accuracy_m: float | None,
    location_source: str,
    source: Literal["live_camera", "manual_upload", "offline_sync"],
    notes: str | None = None,
    track_key: str | None = None,
    preferred_damage_type: str | None = None,
    client_report_id: str | None = None,
) -> tuple[DamageReport, bool]:
    """
    Persist a new DamageReport and its Detection polygons to SQLite.

    Returns `(report, idempotent_hit)` where `idempotent_hit=True` means a duplicate
    `client_report_id` (including a concurrent race) resolved safely to an existing row.
    """
    clean_client_id = client_report_id.strip() if client_report_id and client_report_id.strip() else None
    existing = find_by_client_report_id(db, clean_client_id)
    if existing is not None:
        return existing, True

    now = datetime.now(timezone.utc)
    damage_type, top_confidence = _derive_primary_damage(result.detections, preferred_damage_type)
    severity_est = estimate_visual_severity(
        damage_type=damage_type,
        detections=result.detections,
        confidence=top_confidence,
        total_detections=result.total_detections,
    )

    has_coords = latitude is not None and longitude is not None
    clean_loc_source = location_source if has_coords else "none"
    loc_status = "captured" if has_coords else "awaiting_location"

    report = DamageReport(
        created_at=now,
        last_observed_at=now,
        damage_type=damage_type,
        confidence=round(float(top_confidence), 4),
        latitude=latitude,
        longitude=longitude,
        gps_accuracy_m=gps_accuracy_m if has_coords else None,
        location_source=clean_loc_source,
        location_status=loc_status,
        status="Pending Review",
        source=source,
        observation_count=1,
        track_key=track_key,
        notes=notes.strip() if notes and notes.strip() else None,
        confidence_threshold=result.confidence_threshold,
        image_width=result.image_width,
        image_height=result.image_height,
        original_image_filename=original_filename,
        annotated_image_filename=annotated_filename,
        total_detections=result.total_detections,
        pothole_count=result.pothole_count,
        crack_count=result.crack_count,
        estimated_severity_score=severity_est.score,
        estimated_severity_level=severity_est.level,
        severity_is_estimated=True,
        severity_coverage_pct=severity_est.total_coverage_pct,
        severity_basis=severity_est.basis,
        privacy_applied=result.privacy_applied,
        faces_blurred=result.faces_blurred,
        plates_blurred=result.plates_blurred,
        privacy_note=result.privacy_note,
        client_report_id=clean_client_id,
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
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing_after_race = find_by_client_report_id(db, clean_client_id)
        if existing_after_race is not None:
            return existing_after_race, True
        raise
    db.refresh(report)
    return report, False


def register_or_update_live_report(
    db: Session,
    result: InferenceResult,
    original_filename: str,
    annotated_filename: str,
    latitude: float | None,
    longitude: float | None,
    gps_accuracy_m: float | None,
    location_source: str,
    track_key: str | None,
    preferred_damage_type: str | None,
    notes: str | None,
    duplicate_radius_m: float = DEFAULT_DUPLICATE_RADIUS_M,
    duplicate_window_s: float = DEFAULT_DUPLICATE_WINDOW_S,
) -> tuple[Literal["created", "updated_existing"], str, DamageReport]:
    """
    Register a confirmed live detection, or update observation_count if duplicate.

    Returns (action, reason, report).
    """
    now = datetime.now(timezone.utc)
    damage_type, top_confidence = _derive_primary_damage(result.detections, preferred_damage_type)

    cutoff = now - timedelta(seconds=duplicate_window_s)
    recent_candidates = list(
        db.scalars(
            select(DamageReport)
            .options(selectinload(DamageReport.detections))
            .where(
                DamageReport.damage_type == damage_type,
                DamageReport.last_observed_at >= cutoff,
            )
            .order_by(DamageReport.last_observed_at.desc())
            .limit(100)
        ).all()
    )

    match = find_duplicate_report(
        candidates=recent_candidates,
        damage_type=damage_type,
        latitude=latitude,
        longitude=longitude,
        track_key=track_key,
        now=now,
        duplicate_radius_m=duplicate_radius_m,
        duplicate_window_s=duplicate_window_s,
    )

    if match.report is not None:
        existing = match.report
        existing.observation_count += 1
        existing.last_observed_at = now
        if top_confidence > existing.confidence:
            existing.confidence = round(float(top_confidence), 4)
        # Upgrade coordinates if existing report was awaiting location and GPS is now available.
        if existing.latitude is None and latitude is not None and longitude is not None:
            existing.latitude = latitude
            existing.longitude = longitude
            existing.gps_accuracy_m = gps_accuracy_m
            existing.location_source = location_source
            existing.location_status = "captured"
        db.commit()
        db.refresh(existing)
        return "updated_existing", match.reason, existing

    created, _ = create_report_record(
        db=db,
        result=result,
        original_filename=original_filename,
        annotated_filename=annotated_filename,
        latitude=latitude,
        longitude=longitude,
        gps_accuracy_m=gps_accuracy_m,
        location_source=location_source,
        source="live_camera",
        notes=notes,
        track_key=track_key,
        preferred_damage_type=preferred_damage_type,
    )
    return "created", match.reason, created


def query_reports(
    db: Session,
    damage_type: str = "all",
    status: str = "all",
    severity: str = "all",
    source: str = "all",
    location_status: str = "all",
    search: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    sort_by: Literal["created_at", "confidence", "observation_count", "id"] = "created_at",
    sort_dir: Literal["asc", "desc"] = "desc",
    limit: int = 200,
) -> list[DamageReport]:
    """Query reports with search, category/status/severity/date filters, and ordering."""
    stmt = select(DamageReport).options(selectinload(DamageReport.detections))

    if damage_type == "pothole":
        stmt = stmt.where(or_(DamageReport.damage_type == "pothole", DamageReport.pothole_count > 0))
    elif damage_type == "crack":
        stmt = stmt.where(or_(DamageReport.damage_type == "crack", DamageReport.crack_count > 0))
    elif damage_type == "any_damage":
        stmt = stmt.where(DamageReport.total_detections > 0)
    elif damage_type == "no_damage":
        stmt = stmt.where(DamageReport.total_detections == 0)

    if status and status != "all":
        stmt = stmt.where(DamageReport.status == status)
    if severity and severity != "all":
        stmt = stmt.where(DamageReport.estimated_severity_level == severity)
    if source and source != "all":
        stmt = stmt.where(DamageReport.source == source)
    if location_status and location_status != "all":
        stmt = stmt.where(DamageReport.location_status == location_status)
    if date_from is not None:
        stmt = stmt.where(DamageReport.created_at >= date_from)
    if date_to is not None:
        stmt = stmt.where(DamageReport.created_at <= date_to)
    if search and search.strip():
        term = f"%{search.strip()}%"
        filters = [
            DamageReport.damage_type.ilike(term),
            DamageReport.status.ilike(term),
            DamageReport.notes.ilike(term),
        ]
        if search.strip().isdigit():
            filters.append(DamageReport.id == int(search.strip()))
        stmt = stmt.where(or_(*filters))

    sort_column_map = {
        "created_at": DamageReport.created_at,
        "confidence": DamageReport.confidence,
        "observation_count": DamageReport.observation_count,
        "id": DamageReport.id,
    }
    sort_col = sort_column_map.get(sort_by, DamageReport.created_at)
    order_fn = asc if sort_dir == "asc" else desc
    stmt = stmt.order_by(order_fn(sort_col), desc(DamageReport.id)).limit(limit)

    return list(db.scalars(stmt).all())


def get_report_by_id(db: Session, report_id: int) -> DamageReport | None:
    """Fetch a single report with eager-loaded detections."""
    stmt = (
        select(DamageReport)
        .options(selectinload(DamageReport.detections))
        .where(DamageReport.id == report_id)
    )
    return db.scalars(stmt).first()


def update_report_record(
    db: Session,
    report: DamageReport,
    payload: ReportUpdateRequest,
) -> DamageReport:
    """Apply admin status, notes, or coordinate updates to an existing report."""
    if payload.status is not None:
        report.status = payload.status
    if payload.notes is not None:
        cleaned = payload.notes.strip()
        report.notes = cleaned if cleaned else None
    if payload.latitude is not None and payload.longitude is not None:
        report.latitude = payload.latitude
        report.longitude = payload.longitude
        report.location_source = "manual"
        report.location_status = "captured"

    db.commit()
    db.refresh(report)
    return report


def delete_report_record(db: Session, report: DamageReport) -> tuple[str, str]:
    """Delete report from SQLite and return stored media filenames for cleanup."""
    orig = report.original_image_filename
    ann = report.annotated_image_filename
    db.delete(report)
    db.commit()
    return orig, ann


def get_analytics_summary(db: Session) -> AnalyticsSummaryResponse:
    """Compute dashboard summary statistics and recent detections."""
    total_reports = int(db.scalar(select(func.count(DamageReport.id))) or 0)
    unique_potholes = int(
        db.scalar(select(func.count(DamageReport.id)).where(DamageReport.damage_type == "pothole"))
        or 0
    )
    unique_cracks = int(
        db.scalar(select(func.count(DamageReport.id)).where(DamageReport.damage_type == "crack"))
        or 0
    )
    total_pothole_detections = int(
        db.scalar(select(func.coalesce(func.sum(DamageReport.pothole_count), 0))) or 0
    )
    total_crack_detections = int(
        db.scalar(select(func.coalesce(func.sum(DamageReport.crack_count), 0))) or 0
    )
    pending_review_count = int(
        db.scalar(select(func.count(DamageReport.id)).where(DamageReport.status == "Pending Review"))
        or 0
    )
    verified_count = int(
        db.scalar(select(func.count(DamageReport.id)).where(DamageReport.status == "Verified")) or 0
    )
    resolved_count = int(
        db.scalar(select(func.count(DamageReport.id)).where(DamageReport.status == "Resolved")) or 0
    )
    rejected_count = int(
        db.scalar(select(func.count(DamageReport.id)).where(DamageReport.status == "Rejected")) or 0
    )
    awaiting_location_count = int(
        db.scalar(
            select(func.count(DamageReport.id)).where(
                DamageReport.location_status == "awaiting_location"
            )
        )
        or 0
    )
    geotagged_reports = int(
        db.scalar(
            select(func.count(DamageReport.id)).where(
                DamageReport.latitude.is_not(None),
                DamageReport.longitude.is_not(None),
            )
        )
        or 0
    )

    recent = query_reports(db, limit=6)
    return AnalyticsSummaryResponse(
        total_reports=total_reports,
        unique_potholes=unique_potholes,
        unique_cracks=unique_cracks,
        total_pothole_detections=total_pothole_detections,
        total_crack_detections=total_crack_detections,
        pending_review_count=pending_review_count,
        verified_count=verified_count,
        resolved_count=resolved_count,
        rejected_count=rejected_count,
        awaiting_location_count=awaiting_location_count,
        geotagged_reports=geotagged_reports,
        recent_reports=[serialize_report(r) for r in recent],
    )


def get_damage_distribution(db: Session) -> DamageDistributionResponse:
    """Compute distribution buckets by damage type, status, source, and date."""
    reports = list(db.scalars(select(DamageReport).order_by(DamageReport.created_at.asc())).all())

    def _bucket(values: list[str]) -> list[DistributionItem]:
        counts: dict[str, int] = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        return [DistributionItem(label=k, count=v) for k, v in counts.items()]

    return DamageDistributionResponse(
        by_damage_type=_bucket([r.damage_type for r in reports]),
        by_status=_bucket([r.status for r in reports]),
        by_source=_bucket([r.source for r in reports]),
        by_date=_bucket([r.created_at.strftime("%Y-%m-%d") for r in reports]),
    )


def backfill_missing_severities(db: Session) -> int:
    """Populate estimated severity for pre-existing reports upgraded via column migration."""
    rows = list(
        db.scalars(
            select(DamageReport)
            .options(selectinload(DamageReport.detections))
            .where(
                DamageReport.total_detections > 0,
                or_(
                    DamageReport.estimated_severity_level == "None",
                    DamageReport.estimated_severity_score == 0.0,
                    DamageReport.severity_basis.is_(None),
                ),
            )
        ).all()
    )
    if not rows:
        return 0
    for rep in rows:
        det_outs = [
            DetectionOut(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=json.loads(d.bbox_json),
                mask_polygon=json.loads(d.mask_polygon_json),
                mask_area_px=d.mask_area_px,
                mask_coverage_pct=d.mask_coverage_pct,
            )
            for d in rep.detections
        ]
        est = estimate_visual_severity(
            damage_type=rep.damage_type,
            detections=det_outs,
            confidence=rep.confidence,
            total_detections=rep.total_detections,
        )
        rep.estimated_severity_score = est.score
        rep.estimated_severity_level = est.level
        rep.severity_is_estimated = True
        rep.severity_coverage_pct = est.total_coverage_pct
        rep.severity_basis = est.basis
    db.commit()
    return len(rows)


def get_road_health_map_data(
    db: Session,
    damage_type: str = "all",
    status: str = "all",
    severity: str = "all",
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    cluster_radius_m: float = 50.0,
) -> RoadHealthMapResponse:
    """Build clustered road-health density regions and filtered geotagged report markers."""
    backfill_missing_severities(db)
    reports = query_reports(
        db=db,
        damage_type=damage_type,
        status=status,
        severity=severity,
        date_from=date_from,
        date_to=date_to,
        limit=500,
    )
    geotagged = [r for r in reports if r.latitude is not None and r.longitude is not None]
    clusters_raw = cluster_geotagged_reports(geotagged, cluster_radius_m=cluster_radius_m)

    return RoadHealthMapResponse(
        total_reports=len(reports),
        geotagged_reports=len(geotagged),
        awaiting_location_count=len(reports) - len(geotagged),
        clusters=[RoadHealthClusterOut(**c) for c in clusters_raw],
        reports=[serialize_report(r) for r in geotagged],
    )
