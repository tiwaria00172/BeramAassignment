/**
 * Main application coordinator for BeRAM Road Damage Detection System.
 */

import { fetchHealth, predictDamage, submitDamageReport } from "./api.js";
import { CameraController } from "./camera.js";
import { DashboardController } from "./dashboard.js";
import { GeoController } from "./geo.js";

const state = {
  currentImageBlob: null,
  currentOriginalUrl: null,
  currentAnnotatedBase64: null,
  showingAnnotated: true,
};

const healthBadge = document.getElementById("healthBadge");
const tabButtons = document.querySelectorAll(".tab-btn");
const tabPanels = document.querySelectorAll(".tab-panel");

const startCameraBtn = document.getElementById("startCameraBtn");
const captureBtn = document.getElementById("captureBtn");
const stopCameraBtn = document.getElementById("stopCameraBtn");
const fileInput = document.getElementById("fileInput");
const confSlider = document.getElementById("confSlider");
const confValue = document.getElementById("confValue");
const reanalyzeBtn = document.getElementById("reanalyzeBtn");

const viewSegmentedBtn = document.getElementById("viewSegmentedBtn");
const viewOriginalBtn = document.getElementById("viewOriginalBtn");
const resultImage = document.getElementById("resultImage");
const resultPlaceholder = document.getElementById("resultPlaceholder");
const predictionSummary = document.getElementById("predictionSummary");
const predPotholeCount = document.getElementById("predPotholeCount");
const predCrackCount = document.getElementById("predCrackCount");
const predTimeMs = document.getElementById("predTimeMs");
const detectionList = document.getElementById("detectionList");

const getGpsBtn = document.getElementById("getGpsBtn");
const notesInput = document.getElementById("notesInput");
const submitReportBtn = document.getElementById("submitReportBtn");
const submitFeedback = document.getElementById("submitFeedback");

const filterChips = document.querySelectorAll(".filter-chip");
const refreshDashboardBtn = document.getElementById("refreshDashboardBtn");

const camera = new CameraController({
  videoEl: document.getElementById("cameraVideo"),
  canvasEl: document.getElementById("captureCanvas"),
  previewEl: document.getElementById("capturedPreview"),
  placeholderEl: document.getElementById("cameraPlaceholder"),
  statusEl: document.getElementById("cameraStatus"),
});

const geo = new GeoController({
  statusEl: document.getElementById("gpsStatus"),
  accuracyEl: document.getElementById("gpsAccuracy"),
  latInput: document.getElementById("latInput"),
  lngInput: document.getElementById("lngInput"),
});

const dashboard = new DashboardController({
  kpiTotalEl: document.getElementById("kpiTotalReports"),
  kpiPotholesEl: document.getElementById("kpiPotholes"),
  kpiCracksEl: document.getElementById("kpiCracks"),
  kpiGeotaggedEl: document.getElementById("kpiGeotagged"),
  reportsCountEl: document.getElementById("reportsCountLabel"),
  reportsGridEl: document.getElementById("reportsGrid"),
  mapEl: document.getElementById("damageMap"),
  mapFallbackEl: document.getElementById("mapFallback"),
});

function setFeedback(message, tone = "") {
  submitFeedback.textContent = message;
  submitFeedback.className = `feedback-text ${tone}`.trim();
}

function updateResultView() {
  if (!state.currentOriginalUrl && !state.currentAnnotatedBase64) return;
  resultPlaceholder.classList.add("hidden");
  resultImage.classList.remove("hidden");

  if (state.showingAnnotated && state.currentAnnotatedBase64) {
    resultImage.src = state.currentAnnotatedBase64;
    viewSegmentedBtn.classList.add("active");
    viewOriginalBtn.classList.remove("active");
  } else if (state.currentOriginalUrl) {
    resultImage.src = state.currentOriginalUrl;
    viewOriginalBtn.classList.add("active");
    viewSegmentedBtn.classList.remove("active");
  }
}

function renderDetections(data) {
  state.currentAnnotatedBase64 = data.annotated_image_base64;
  state.showingAnnotated = true;
  viewSegmentedBtn.disabled = false;
  viewOriginalBtn.disabled = false;
  updateResultView();

  predictionSummary.classList.remove("hidden");
  predPotholeCount.textContent = String(data.pothole_count);
  predCrackCount.textContent = String(data.crack_count);
  predTimeMs.textContent = `${data.inference_time_ms} ms`;

  detectionList.innerHTML = "";
  if (!data.detections.length) {
    const empty = document.createElement("div");
    empty.className = "detection-item";
    empty.textContent = "No potholes or cracks detected above the current confidence threshold.";
    detectionList.appendChild(empty);
    return;
  }

  data.detections.forEach((det, index) => {
    const item = document.createElement("div");
    item.className = "detection-item";

    const left = document.createElement("div");
    const badge = document.createElement("span");
    badge.className = det.class_name === "pothole" ? "badge badge-pothole" : "badge badge-crack";
    badge.textContent = `#${index + 1} ${det.class_name}`;
    left.appendChild(badge);

    const right = document.createElement("div");
    right.className = "muted-note";
    right.textContent = `Conf ${(det.confidence * 100).toFixed(1)}% · Mask ${det.mask_coverage_pct}% (${det.mask_polygon.length} pts)`;

    item.append(left, right);
    detectionList.appendChild(item);
  });
}

async function analyzeCurrentImage() {
  if (!state.currentImageBlob) return;
  const conf = Number(confSlider.value);
  setFeedback("Running YOLOv8 segmentation...", "");
  reanalyzeBtn.disabled = true;
  submitReportBtn.disabled = true;

  try {
    const data = await predictDamage(state.currentImageBlob, conf);
    renderDetections(data);
    submitReportBtn.disabled = false;
    setFeedback("Segmentation complete. Attach GPS (optional) and submit report.", "success");
  } catch (err) {
    setFeedback(err.message || "Prediction failed.", "error");
  } finally {
    reanalyzeBtn.disabled = false;
  }
}

function setCapturedImage(blob, previewUrl) {
  if (state.currentOriginalUrl) {
    URL.revokeObjectURL(state.currentOriginalUrl);
  }
  state.currentImageBlob = blob;
  state.currentOriginalUrl = previewUrl;
  reanalyzeBtn.disabled = false;
  submitReportBtn.disabled = false;
}

async function checkBackendHealth() {
  try {
    const health = await fetchHealth();
    if (health.status === "ok" && health.model_loaded) {
      healthBadge.textContent = `Model ready (${Object.values(health.classes).join(", ")})`;
      healthBadge.className = "status-pill status-ok";
    } else {
      healthBadge.textContent = "Model degraded";
      healthBadge.className = "status-pill status-error";
    }
  } catch {
    healthBadge.textContent = "Backend offline";
    healthBadge.className = "status-pill status-error";
  }
}

// Tab switching
tabButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const target = btn.dataset.tab;
    tabButtons.forEach((b) => b.classList.toggle("active", b === btn));
    tabPanels.forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${target}`));

    if (target === "dashboard") {
      dashboard.initMap();
      await dashboard.refresh();
    }
  });
});

// Camera & File controls
startCameraBtn.addEventListener("click", async () => {
  try {
    await camera.start();
    captureBtn.disabled = false;
    stopCameraBtn.classList.remove("hidden");
  } catch (err) {
    setFeedback(err.message, "error");
  }
});

stopCameraBtn.addEventListener("click", () => {
  camera.stop();
  captureBtn.disabled = true;
  stopCameraBtn.classList.add("hidden");
});

captureBtn.addEventListener("click", async () => {
  try {
    const { blob, previewUrl } = await camera.captureFrameBlob();
    camera.stop();
    captureBtn.disabled = true;
    stopCameraBtn.classList.add("hidden");
    setCapturedImage(blob, previewUrl);
    await analyzeCurrentImage();
  } catch (err) {
    setFeedback(err.message, "error");
  }
});

fileInput.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (camera.isStreaming) {
    camera.stop();
    captureBtn.disabled = true;
    stopCameraBtn.classList.add("hidden");
  }
  const previewUrl = URL.createObjectURL(file);
  camera.showPreviewUrl(previewUrl);
  camera.setStatus(`Loaded: ${file.name}`);
  setCapturedImage(file, previewUrl);
  await analyzeCurrentImage();
  fileInput.value = "";
});

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

reanalyzeBtn.addEventListener("click", analyzeCurrentImage);

viewSegmentedBtn.addEventListener("click", () => {
  state.showingAnnotated = true;
  updateResultView();
});

viewOriginalBtn.addEventListener("click", () => {
  state.showingAnnotated = false;
  updateResultView();
});

// GPS & Report submission
getGpsBtn.addEventListener("click", async () => {
  try {
    await geo.requestLocation();
  } catch (err) {
    setFeedback(err.message, "error");
  }
});

submitReportBtn.addEventListener("click", async () => {
  if (!state.currentImageBlob) {
    setFeedback("Capture or upload a road image first.", "error");
    return;
  }

  let coords;
  try {
    coords = geo.getCoordinates();
  } catch (err) {
    setFeedback(err.message, "error");
    return;
  }

  submitReportBtn.disabled = true;
  setFeedback("Saving report and segmentation masks...", "");

  try {
    const report = await submitDamageReport({
      imageBlob: state.currentImageBlob,
      latitude: coords.latitude,
      longitude: coords.longitude,
      locationSource: coords.locationSource,
      notes: notesInput.value.trim(),
      conf: Number(confSlider.value),
    });
    notesInput.value = "";
    setFeedback(
      `Report #${report.id} saved (${report.pothole_count} pothole, ${report.crack_count} crack).`,
      "success"
    );
  } catch (err) {
    setFeedback(err.message || "Failed to submit report.", "error");
  } finally {
    submitReportBtn.disabled = false;
  }
});

// Dashboard filters
filterChips.forEach((chip) => {
  chip.addEventListener("click", async () => {
    filterChips.forEach((c) => c.classList.toggle("active", c === chip));
    await dashboard.refresh(chip.dataset.filter || "all");
  });
});

refreshDashboardBtn.addEventListener("click", () => dashboard.refresh());

// Initialize app
checkBackendHealth();
