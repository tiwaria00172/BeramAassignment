"""SQLAlchemy ORM models for road damage reports and segmentation detections."""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def _utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class DamageReport(Base):
    """Persisted road damage inspection report with GPS, tracking, and review workflow."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )
    last_observed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )
    damage_type: Mapped[str] = mapped_column(String(32), default="none", nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_source: Mapped[str] = mapped_column(String(32), default="none", nullable=False)
    location_status: Mapped[str] = mapped_column(
        String(32), default="awaiting_location", nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), default="Pending Review", nullable=False, index=True
    )
    source: Mapped[str] = mapped_column(
        String(32), default="manual_upload", nullable=False, index=True
    )
    observation_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    track_key: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    image_width: Mapped[int] = mapped_column(Integer, nullable=False)
    image_height: Mapped[int] = mapped_column(Integer, nullable=False)
    original_image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    annotated_image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    total_detections: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pothole_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    crack_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_severity_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    estimated_severity_level: Mapped[str] = mapped_column(
        String(24), default="None", nullable=False, index=True
    )
    severity_is_estimated: Mapped[bool] = mapped_column(default=True, nullable=False)
    severity_coverage_pct: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    severity_basis: Mapped[str | None] = mapped_column(String(255), nullable=True)
    privacy_applied: Mapped[bool] = mapped_column(default=False, nullable=False)
    faces_blurred: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    plates_blurred: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    privacy_note: Mapped[str | None] = mapped_column(String(255), nullable=True)
    client_report_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, unique=True, index=True
    )

    detections: Mapped[list["Detection"]] = relationship(
        "Detection",
        back_populates="report",
        cascade="all, delete-orphan",
        order_by="Detection.id",
    )


class Detection(Base):
    """Individual segmentation instance detected within a DamageReport."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    report_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False)
    mask_polygon_json: Mapped[str] = mapped_column(Text, nullable=False)
    mask_area_px: Mapped[float] = mapped_column(Float, nullable=False)
    mask_coverage_pct: Mapped[float] = mapped_column(Float, nullable=False)

    report: Mapped["DamageReport"] = relationship("DamageReport", back_populates="detections")
