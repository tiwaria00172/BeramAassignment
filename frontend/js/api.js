/**
 * API client helpers for BeRAM Road Damage Detection System.
 */

async function handleJsonResponse(response) {
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errData = await response.json();
      if (errData && errData.detail) {
        message = typeof errData.detail === "string"
          ? errData.detail
          : JSON.stringify(errData.detail);
      }
    } catch {
      // Keep default status message when body is not JSON.
    }
    throw new Error(message);
  }
  if (response.status === 204) {
    return null;
  }
  return response.json();
}

export async function fetchHealth() {
  const res = await fetch("/health");
  return handleJsonResponse(res);
}

export async function predictDamage(imageBlob, conf = 0.25) {
  const formData = new FormData();
  formData.append("file", imageBlob, "capture.jpg");
  const res = await fetch(`/predict?conf=${encodeURIComponent(conf)}`, {
    method: "POST",
    body: formData,
  });
  return handleJsonResponse(res);
}

export async function submitDamageReport({
  imageBlob,
  latitude,
  longitude,
  locationSource,
  notes,
  conf,
}) {
  const formData = new FormData();
  formData.append("file", imageBlob, "report.jpg");
  if (latitude !== null && longitude !== null) {
    formData.append("latitude", String(latitude));
    formData.append("longitude", String(longitude));
  }
  formData.append("location_source", locationSource || "none");
  if (notes) {
    formData.append("notes", notes);
  }
  formData.append("conf", String(conf));

  const res = await fetch("/reports", {
    method: "POST",
    body: formData,
  });
  return handleJsonResponse(res);
}

export async function fetchReports(damageType = "all") {
  const res = await fetch(`/reports?damage_type=${encodeURIComponent(damageType)}`);
  return handleJsonResponse(res);
}

export async function fetchStats(damageType = "all") {
  const res = await fetch(`/stats?damage_type=${encodeURIComponent(damageType)}`);
  return handleJsonResponse(res);
}

export async function deleteReport(reportId) {
  const res = await fetch(`/reports/${encodeURIComponent(reportId)}`, {
    method: "DELETE",
  });
  return handleJsonResponse(res);
}
