/**
 * REST API client for BeRAM v2 (/api/* endpoints).
 */

async function handleJson(response) {
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data?.detail) {
        message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // Non-JSON error body
    }
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}

export async function fetchHealth() {
  return handleJson(await fetch("/api/health"));
}

export async function fetchModelInfo() {
  return handleJson(await fetch("/api/model-info"));
}

export async function predictImage(imageBlob, { conf = 0.25, imgsz = 640, privacyBlur = true } = {}) {
  const formData = new FormData();
  formData.append("file", imageBlob, "upload.jpg");
  const url = `/api/predict?conf=${encodeURIComponent(conf)}&imgsz=${encodeURIComponent(imgsz)}&privacy_blur=${encodeURIComponent(privacyBlur)}`;
  return handleJson(await fetch(url, { method: "POST", body: formData }));
}

export async function liveDetectFrame(imageBlob, { conf = 0.25, imgsz = 480 } = {}) {
  const formData = new FormData();
  formData.append("file", imageBlob, "frame.jpg");
  const url = `/api/live/detect?conf=${encodeURIComponent(conf)}&imgsz=${encodeURIComponent(imgsz)}&render_annotated=false`;
  return handleJson(await fetch(url, { method: "POST", body: formData }));
}

export async function registerLiveDamage({
  imageBlob,
  latitude,
  longitude,
  gpsAccuracyM,
  locationSource,
  trackKey,
  damageType,
  conf,
  duplicateRadiusM,
  duplicateWindowS,
  notes,
  privacyBlur = true,
}) {
  const formData = new FormData();
  formData.append("file", imageBlob, "live_damage.jpg");
  if (latitude !== null && longitude !== null) {
    formData.append("latitude", String(latitude));
    formData.append("longitude", String(longitude));
    if (gpsAccuracyM !== null && gpsAccuracyM !== undefined) {
      formData.append("gps_accuracy_m", String(gpsAccuracyM));
    }
  }
  formData.append("location_source", locationSource || "none");
  if (trackKey) formData.append("track_key", trackKey);
  if (damageType) formData.append("damage_type", damageType);
  if (notes) formData.append("notes", notes);
  formData.append("conf", String(conf));
  formData.append("duplicate_radius_m", String(duplicateRadiusM));
  formData.append("duplicate_window_s", String(duplicateWindowS));
  formData.append("privacy_blur", String(privacyBlur));

  return handleJson(await fetch("/api/live/register", { method: "POST", body: formData }));
}

export async function createManualReport({
  imageBlob,
  latitude,
  longitude,
  gpsAccuracyM,
  locationSource,
  notes,
  conf,
  privacyBlur = true,
  clientReportId = null,
  source = "manual_upload",
  preferredDamageType = null,
}) {
  const formData = new FormData();
  formData.append("file", imageBlob, "manual_report.jpg");
  if (latitude !== null && longitude !== null) {
    formData.append("latitude", String(latitude));
    formData.append("longitude", String(longitude));
    if (gpsAccuracyM !== null && gpsAccuracyM !== undefined) {
      formData.append("gps_accuracy_m", String(gpsAccuracyM));
    }
  }
  formData.append("location_source", locationSource || "none");
  if (notes) formData.append("notes", notes);
  formData.append("conf", String(conf));
  formData.append("privacy_blur", String(privacyBlur));
  if (clientReportId) formData.append("client_report_id", clientReportId);
  formData.append("source", source);
  if (preferredDamageType && preferredDamageType !== "unspecified") {
    formData.append("preferred_damage_type", preferredDamageType);
  }

  return handleJson(await fetch("/api/reports", { method: "POST", body: formData }));
}

export async function fetchReports(params = {}) {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") {
      query.set(k, String(v));
    }
  });
  return handleJson(await fetch(`/api/reports?${query.toString()}`));
}

export async function fetchReport(reportId) {
  return handleJson(await fetch(`/api/reports/${encodeURIComponent(reportId)}`));
}

export async function updateReport(reportId, payload) {
  return handleJson(
    await fetch(`/api/reports/${encodeURIComponent(reportId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function deleteReport(reportId) {
  return handleJson(
    await fetch(`/api/reports/${encodeURIComponent(reportId)}`, { method: "DELETE" })
  );
}

export async function fetchAnalyticsSummary() {
  return handleJson(await fetch("/api/analytics/summary"));
}

export async function fetchDamageDistribution() {
  return handleJson(await fetch("/api/analytics/damage-distribution"));
}

export async function fetchRoadHealthMap(params = {}) {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") {
      query.set(k, String(v));
    }
  });
  return handleJson(await fetch(`/api/map/road-health?${query.toString()}`));
}
