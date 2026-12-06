"""
Transparent road-damage severity estimation and spatial road-health clustering.

Scoring Formula (Heuristic Visual Estimate — NOT physical depth/width ground truth):
    score = clamp(
        base_class_weight (pothole=35.0, crack=20.0)
        + min(total_mask_coverage_pct * 2.5, 40.0)
        + min(max(total_detections - 1, 0) * 6.0, 15.0)
        + peak_confidence * 10.0,
        0.0,
        100.0,
    )
Levels: Critical (>=80), High (>=60), Moderate (>=35), Low (>0), None (0 detections).
Limitations: Reflects 2D image mask coverage and model confidence only; does not measure
physical pothole depth, camera angle/distance, or road-bed structural failure.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.schemas import DetectionOut
from backend.tracker import haversine_distance_m


@dataclass
class SeverityEstimate:
    """Estimated visual severity derived from segmentation outputs (not physical depth truth)."""

    score: float
    level: str
    total_coverage_pct: float
    basis: str


def estimate_visual_severity(
    damage_type: str,
    detections: list[DetectionOut],
    confidence: float,
    total_detections: int,
) -> SeverityEstimate:
    """
    Estimate visual damage severity (0-100) from class, mask area coverage, count, and confidence.

    Explicitly documented as a heuristic estimate rather than ground-truth physical depth/width.
    """
    if total_detections <= 0 or damage_type == "none":
        return SeverityEstimate(
            score=0.0,
            level="None",
            total_coverage_pct=0.0,
            basis="No road damage detections above confidence threshold",
        )

    dtype = damage_type.lower()
    base = 35.0 if dtype == "pothole" else 20.0
    total_coverage = round(sum(float(d.mask_coverage_pct) for d in detections), 2)
    coverage_pts = min(total_coverage * 2.5, 40.0)
    multi_pts = min(max(total_detections - 1, 0) * 6.0, 15.0)
    conf_pts = max(0.0, min(float(confidence), 1.0)) * 10.0

    score = round(min(100.0, base + coverage_pts + multi_pts + conf_pts), 1)
    if score >= 80.0:
        level = "Critical"
    elif score >= 60.0:
        level = "High"
    elif score >= 35.0:
        level = "Moderate"
    else:
        level = "Low"

    basis = (
        f"Estimated (not ground truth): base={base:.0f} (class={dtype}) + "
        f"coverage={coverage_pts:.1f} ({total_coverage:.2f}% mask area) + "
        f"multi={multi_pts:.0f} ({total_detections} dets) + conf={conf_pts:.1f} ({confidence * 100:.0f}%)"
    )
    return SeverityEstimate(
        score=score,
        level=level,
        total_coverage_pct=total_coverage,
        basis=basis,
    )


def classify_density_tier(
    report_count: int,
    weighted_density: float,
    avg_severity_score: float,
) -> tuple[str, str]:
    """Map spatial cluster density and severity into Green / Yellow / Orange / Red tiers."""
    if report_count <= 1 and avg_severity_score < 50.0 and weighted_density < 2.2:
        return "Low", "green"
    if weighted_density < 4.5 and avg_severity_score < 70.0:
        return "Moderate", "yellow"
    if weighted_density < 8.0:
        return "High", "orange"
    return "Very High", "red"


def cluster_geotagged_reports(
    reports: list,
    cluster_radius_m: float = 50.0,
) -> list[dict]:
    """
    Group real geotagged reports within `cluster_radius_m` into road-health density regions.

    Never fabricates locations; reports without coordinates are excluded from spatial clusters.
    """
    geotagged = [r for r in reports if r.latitude is not None and r.longitude is not None]
    clusters: list[dict] = []

    for rep in geotagged:
        placed = False
        for cluster in clusters:
            dist = haversine_distance_m(
                rep.latitude,
                rep.longitude,
                cluster["center_lat"],
                cluster["center_lng"],
            )
            if dist <= cluster_radius_m:
                cluster["items"].append(rep)
                n = len(cluster["items"])
                cluster["center_lat"] = sum(r.latitude for r in cluster["items"]) / n
                cluster["center_lng"] = sum(r.longitude for r in cluster["items"]) / n
                placed = True
                break

        if not placed:
            clusters.append(
                {
                    "center_lat": float(rep.latitude),
                    "center_lng": float(rep.longitude),
                    "items": [rep],
                }
            )

    results: list[dict] = []
    for idx, cluster in enumerate(clusters, start=1):
        items = cluster["items"]
        count = len(items)
        total_obs = sum(int(r.observation_count) for r in items)
        potholes = sum(1 for r in items if r.damage_type == "pothole")
        cracks = sum(1 for r in items if r.damage_type == "crack")

        weighted_density = sum(
            max(1, int(r.observation_count))
            * (1.5 if r.damage_type == "pothole" else 1.0)
            * (0.6 + float(r.estimated_severity_score) / 100.0)
            for r in items
        )
        avg_sev = round(sum(float(r.estimated_severity_score) for r in items) / max(count, 1), 1)
        max_sev = max(items, key=lambda r: float(r.estimated_severity_score)).estimated_severity_level
        density_level, health_color = classify_density_tier(count, weighted_density, avg_sev)
        latest_dt = max(r.created_at for r in items)

        results.append(
            {
                "cluster_id": idx,
                "latitude": round(cluster["center_lat"], 6),
                "longitude": round(cluster["center_lng"], 6),
                "radius_m": cluster_radius_m,
                "report_count": count,
                "total_observations": total_obs,
                "pothole_count": potholes,
                "crack_count": cracks,
                "avg_severity_score": avg_sev,
                "max_severity_level": max_sev,
                "density_level": density_level,
                "health_color": health_color,
                "report_ids": [r.id for r in items],
                "latest_report_at": latest_dt,
            }
        )

    return results
