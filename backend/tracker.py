"""Multi-factor spatial, temporal, class, and track-ID duplicate prevention."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from backend.models import DamageReport


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance between two WGS84 points in meters."""
    earth_radius_m = 6_371_000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return earth_radius_m * c


def _extract_session_prefix(track_key: str | None) -> str | None:
    """Extract scanning session prefix from `<session_id>:<track_id>` keys."""
    if not track_key or ":" not in track_key:
        return None
    return track_key.split(":", 1)[0]


def _normalize_utc(dt: datetime) -> datetime:
    """Ensure SQLite naive or aware datetime is compared in UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass
class DuplicateMatch:
    """Result of evaluating candidate live damage against existing reports."""

    report: DamageReport | None
    reason: str


def find_duplicate_report(
    candidates: list[DamageReport],
    damage_type: str,
    latitude: float | None,
    longitude: float | None,
    track_key: str | None,
    now: datetime,
    duplicate_radius_m: float,
    duplicate_window_s: float,
) -> DuplicateMatch:
    """
    Determine whether a newly confirmed live detection belongs to an existing report.

    Combines four signals so GPS alone is never the sole determinant:
    1. Visual object track key (`<session>:<track_id>`)
    2. Damage class (`pothole` vs `crack`)
    3. Temporal window (`last_observed_at` within `duplicate_window_s`)
    4. Spatial GPS proximity (`haversine_distance_m <= duplicate_radius_m`)
    """
    incoming_session = _extract_session_prefix(track_key)
    cutoff = _normalize_utc(now) - timedelta(seconds=duplicate_window_s)

    for existing in candidates:
        if existing.damage_type.lower() != damage_type.lower():
            continue

        last_seen = _normalize_utc(existing.last_observed_at)
        if last_seen < cutoff:
            continue

        # 1. Exact same visual tracker ID from the active live scanning session.
        if track_key and existing.track_key == track_key:
            return DuplicateMatch(
                report=existing,
                reason=f"Matched active visual track {track_key} within {duplicate_window_s:.0f}s",
            )

        existing_session = _extract_session_prefix(existing.track_key)
        same_session_different_track = (
            incoming_session is not None
            and existing_session is not None
            and incoming_session == existing_session
            and track_key != existing.track_key
        )

        # If two distinct visual tracks exist in the same live camera session, keep them separate
        # unless their GPS coordinates are absent/identical AND caller did not separate tracks.
        if same_session_different_track:
            continue

        # 2. Cross-session or un-tracked match requires BOTH temporal proximity and GPS proximity.
        if (
            latitude is not None
            and longitude is not None
            and existing.latitude is not None
            and existing.longitude is not None
        ):
            dist_m = haversine_distance_m(latitude, longitude, existing.latitude, existing.longitude)
            if dist_m <= duplicate_radius_m:
                return DuplicateMatch(
                    report=existing,
                    reason=(
                        f"Matched {damage_type} report #{existing.id} within {dist_m:.1f}m "
                        f"and {duplicate_window_s:.0f}s"
                    ),
                )

    return DuplicateMatch(report=None, reason="New unique damage instance")
