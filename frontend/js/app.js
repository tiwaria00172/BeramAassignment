/**
 * Main BeRAM v2 coordinator: 6-section navigation, live >=5 FPS pipeline,
 * multi-frame tracking, automatic registration, manual upload, and persistent settings.
 */

import {
  createManualReport,
  fetchHealth,
  fetchModelInfo,
  liveDetectFrame,
  predictImage,
  registerLiveDamage,
} from "./api.js";
import { CameraController } from "./camera.js";
import { DashboardController } from "./dashboard.js";
import { GeoTracker } from "./geo.js";
import { FrameObjectTracker } from "./live_tracker.js";
import {
  clearSyncedOfflineReports,
  generateClientReportId,
  listOfflineReports,
  saveOfflineReport,
  updateOfflineReport,
} from "./offline_db.js";

const SETTINGS_STORAGE_KEY = "beram_v2_settings";

function loadSettings() {
  const defaults = {
    confThreshold: 0.25,
    confirmFrames: 3,
    autoRegister: true,
    privacyBlur: true,
    liveImgSize: 480,
    jpegQuality: 0.72,
    duplicateRadiusM: 15,
    duplicateWindowS: 120,
  };
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    return raw ? { ...defaults, ...JSON.parse(raw) } : defaults;
  } catch {
    return defaults;
  }
}

const settings = loadSettings();

const state = {
  scanning: false,
  paused: false,
  sessionToken: 0,
  loopActive: false,
  sessionUniqueCount: 0,
  sessionDuplicateCount: 0,
  frameTimestamps: [],
  manualBlob: null,
  manualPreviewUrl: null,
  manualAnnotatedB64: null,
  manualShowingMask: true,
};

const tracker = new FrameObjectTracker({ maxMissingFrames: 6 });
const dashboard = new DashboardController();

const camera = new CameraController({
  videoEl: document.getElementById("cameraVideo"),
  canvasEl: document.getElementById("captureCanvas"),
  overlayCanvasEl: document.getElementById("liveOverlayCanvas"),
  previewEl: null,
  placeholderEl: document.getElementById("cameraPlaceholder"),
  statusEl: document.getElementById("liveScanStatus"),
});

const geo = new GeoTracker({
  headerBadgeEl: document.getElementById("headerGpsBadge"),
  liveCoordsEl: document.getElementById("liveGpsDisplay"),
  manualLatEl: document.getElementById("manualLatInput"),
  manualLngEl: document.getElementById("manualLngInput"),
  manualStatusEl: document.getElementById("manualGpsStatus"),
});

// UI references
const navButtons = document.querySelectorAll(".nav-tab");
const sections = document.querySelectorAll(".app-section");
const healthBadge = document.getElementById("headerHealthBadge");

const startScanBtn = document.getElementById("startScanBtn");
const pauseScanBtn = document.getElementById("pauseScanBtn");
const stopScanBtn = document.getElementById("stopScanBtn");
const autoRegToggle = document.getElementById("autoRegToggle");
const autoRegStatusText = document.getElementById("autoRegStatusText");
const liveConfSlider = document.getElementById("liveConfSlider");
const liveConfValue = document.getElementById("liveConfValue");
const liveConfirmFramesSelect = document.getElementById("liveConfirmFramesSelect");

const metricFps = document.getElementById("metricFps");
const metricLatency = document.getElementById("metricLatency");
const metricE2E = document.getElementById("metricE2E");
const metricUniqueSession = document.getElementById("metricUniqueSession");
const metricDuplicates = document.getElementById("metricDuplicates");
const liveToastFeed = document.getElementById("liveToastFeed");
const liveDetectionsList = document.getElementById("liveDetectionsList");

// Manual upload elements
const manualFileInput = document.getElementById("manualFileInput");
const manualConfSlider = document.getElementById("manualConfSlider");
const manualConfValue = document.getElementById("manualConfValue");
const manualAnalyzeBtn = document.getElementById("manualAnalyzeBtn");
const manualSubmitBtn = document.getElementById("manualSubmitBtn");
const manualGetGpsBtn = document.getElementById("manualGetGpsBtn");
const manualNotesInput = document.getElementById("manualNotesInput");
const manualPreviewImg = document.getElementById("manualPreviewImg");
const manualPlaceholder = document.getElementById("manualPlaceholder");
const manualViewMaskBtn = document.getElementById("manualViewMaskBtn");
const manualViewOrigBtn = document.getElementById("manualViewOrigBtn");
const manualResultSummary = document.getElementById("manualResultSummary");
const manualFeedback = document.getElementById("manualFeedback");

function pushToast(message, tone = "info") {
  const item = document.createElement("div");
  item.className = `toast-item toast-${tone}`;
  const time = new Date().toLocaleTimeString();
  item.textContent = `[${time}] ${message}`;
  liveToastFeed.prepend(item);
  while (liveToastFeed.children.length > 8) {
    liveToastFeed.removeChild(liveToastFeed.lastChild);
  }
}

function updateAutoRegUI() {
  autoRegToggle.checked = settings.autoRegister;
  autoRegStatusText.textContent = settings.autoRegister ? "Auto-Register: ON" : "Auto-Register: OFF";
  autoRegStatusText.className = `status-pill ${settings.autoRegister ? "status-ok" : ""}`.trim();
}

function syncSettingsControls() {
  liveConfSlider.value = String(settings.confThreshold);
  liveConfValue.textContent = settings.confThreshold.toFixed(2);
  liveConfirmFramesSelect.value = String(settings.confirmFrames);
  manualConfSlider.value = String(settings.confThreshold);
  manualConfValue.textContent = settings.confThreshold.toFixed(2);
  updateAutoRegUI();

  document.getElementById("setConfInput").value = String(settings.confThreshold);
  document.getElementById("setConfirmInput").value = String(settings.confirmFrames);
  document.getElementById("setAutoRegInput").checked = settings.autoRegister;
  document.getElementById("setPrivacyBlurInput").checked = settings.privacyBlur;
  document.getElementById("setImgSizeInput").value = String(settings.liveImgSize);
  document.getElementById("setJpegQualityInput").value = String(settings.jpegQuality);
  document.getElementById("setDupRadiusInput").value = String(settings.duplicateRadiusM);
  document.getElementById("setDupWindowInput").value = String(settings.duplicateWindowS);
}

function computeMeasuredFps(nowMs) {
  state.frameTimestamps.push(nowMs);
  // Keep trailing 2.5 seconds of real completed frames
  while (state.frameTimestamps.length > 1 && nowMs - state.frameTimestamps[0] > 2500) {
    state.frameTimestamps.shift();
  }
  if (state.frameTimestamps.length < 2) return 0;
  const elapsedSec = (state.frameTimestamps[state.frameTimestamps.length - 1] - state.frameTimestamps[0]) / 1000;
  return elapsedSec > 0 ? (state.frameTimestamps.length - 1) / elapsedSec : 0;
}

function renderLiveDetectionsPanel(enriched) {
  liveDetectionsList.innerHTML = "";
  if (!enriched.length) {
    liveDetectionsList.innerHTML = `<div class="muted-note">Scanning road surface — no detections in current frame.</div>`;
    return;
  }
  enriched.forEach((det) => {
    const row = document.createElement("div");
    row.className = "detection-row";
    const statusText = det.registered
      ? `Registered (#${det.trackRef.reportId})`
      : det.confirmed
        ? "Confirming..."
        : `Track #T${det.trackId} (${det.hits}/${settings.confirmFrames} frames)`;
    row.innerHTML = `
      <span class="badge ${det.class_name === "pothole" ? "badge-pothole" : "badge-crack"}">
        #T${det.trackId} ${det.class_name} ${(det.confidence * 100).toFixed(0)}%
      </span>
      <span class="muted-note">${statusText} · Mask ${det.mask_coverage_pct}%</span>
    `;
    liveDetectionsList.appendChild(row);
  });
}

async function handleAutoRegistration(blob, enrichedDetections) {
  if (!settings.autoRegister) return;
  const coords = geo.getLiveCoordinates();

  // Trigger registration/update for confirmed tracks sequentially without overlapping calls per track.
  for (const det of enrichedDetections) {
    const track = det.trackRef;
    if (!det.confirmed || track.registering) continue;

    const needsInitialRegister = !track.registered;
    const needsObservationSync =
      track.registered && tracker.frameIndex - track.lastRegisteredFrame >= 8;

    if (!needsInitialRegister && !needsObservationSync) continue;

    track.registering = true;
    // Fire registration without blocking the live frame inference loop, while guarding track.registering.
    registerLiveDamage({
      imageBlob: blob,
      latitude: coords.latitude,
      longitude: coords.longitude,
      gpsAccuracyM: coords.gpsAccuracyM,
      locationSource: coords.locationSource,
      trackKey: track.trackKey,
      damageType: det.class_name,
      conf: settings.confThreshold,
      duplicateRadiusM: settings.duplicateRadiusM,
      duplicateWindowS: settings.duplicateWindowS,
      privacyBlur: settings.privacyBlur,
    })
      .then((res) => {
        track.registered = true;
        track.lastRegisteredFrame = tracker.frameIndex;
        track.reportId = res.report.id;

        if (res.action === "created") {
          state.sessionUniqueCount += 1;
          metricUniqueSession.textContent = String(state.sessionUniqueCount);
          const locNote = res.report.location_status === "awaiting_location" ? " (Awaiting Location)" : "";
          pushToast(
            `Registered Report #${res.report.id}: ${res.report.damage_type} (${(res.report.confidence * 100).toFixed(0)}%)${locNote}`,
            "success"
          );
        } else {
          state.sessionDuplicateCount += 1;
          metricDuplicates.textContent = String(state.sessionDuplicateCount);
          pushToast(
            `Duplicate prevented: updated Report #${res.report.id} (obs #${res.report.observation_count})`,
            "info"
          );
        }
      })
      .catch((err) => {
        pushToast(`Auto-register skipped: ${err.message}`, "error");
      })
      .finally(() => {
        track.registering = false;
      });
  }
}

async function runLiveScanningLoop(token) {
  if (state.loopActive) return;
  state.loopActive = true;

  try {
    while (state.scanning && !state.paused && camera.isStreaming && token === state.sessionToken) {
      const frameStart = performance.now();
      try {
        const { blob } = await camera.captureFrameBlob({
          maxDimension: settings.liveImgSize,
          quality: settings.jpegQuality,
        });

        if (!state.scanning || state.paused || token !== state.sessionToken) break;

        const data = await liveDetectFrame(blob, {
          conf: settings.confThreshold,
          imgsz: settings.liveImgSize,
        });

        if (!state.scanning || state.paused || token !== state.sessionToken) break;

        const enriched = tracker.update(
          data.detections,
          data.image_width,
          data.image_height,
          settings.confirmFrames
        );

        camera.drawLiveSegmentation(enriched, data.image_width, data.image_height);
        renderLiveDetectionsPanel(enriched);

        const nowMs = performance.now();
        const e2eMs = Math.round(nowMs - frameStart);
        const fps = computeMeasuredFps(nowMs);
        metricFps.textContent = fps > 0 ? fps.toFixed(1) : "-";
        metricLatency.textContent = `${data.inference_time_ms.toFixed(0)} ms`;
        metricE2E.textContent = `${e2eMs} ms`;

        handleAutoRegistration(blob, enriched);
      } catch (err) {
        pushToast(`Frame error: ${err.message}`, "error");
        await new Promise((r) => setTimeout(r, 350));
      }

      // Micro-yield so UI buttons remain responsive on mobile
      await new Promise((r) => setTimeout(r, 10));
    }
  } finally {
    state.loopActive = false;
  }
}

async function startScanning() {
  try {
    await camera.start();
    // Request GPS permission automatically alongside scanning (non-fatal if denied).
    geo.startWatching().catch((err) => pushToast(err.message, "info"));

    tracker.reset();
    state.frameTimestamps = [];
    state.scanning = true;
    state.paused = false;
    state.sessionToken += 1;

    startScanBtn.disabled = true;
    pauseScanBtn.disabled = false;
    stopScanBtn.disabled = false;
    pauseScanBtn.textContent = "Pause Scanning";
    pushToast("Live road scanning started.", "info");
    runLiveScanningLoop(state.sessionToken);
  } catch (err) {
    pushToast(err.message, "error");
  }
}

function stopScanning() {
  state.scanning = false;
  state.paused = false;
  state.sessionToken += 1;
  camera.stop();
  geo.stopWatching();
  metricFps.textContent = "0.0";
  startScanBtn.disabled = false;
  pauseScanBtn.disabled = true;
  stopScanBtn.disabled = true;
  pauseScanBtn.textContent = "Pause Scanning";
  pushToast("Live scanning stopped.", "info");
}

function togglePauseScanning() {
  if (!state.scanning) return;
  state.paused = !state.paused;
  if (state.paused) {
    state.sessionToken += 1;
    camera.setStatus("Paused");
    camera.clearOverlay();
    pauseScanBtn.textContent = "Resume Scanning";
    pushToast("Scanning paused.", "info");
  } else {
    state.frameTimestamps = [];
    state.sessionToken += 1;
    camera.setStatus("Scanning Live");
    pauseScanBtn.textContent = "Pause Scanning";
    runLiveScanningLoop(state.sessionToken);
  }
}

// Navigation across 6 sections
async function switchSection(sectionName) {
  navButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.section === sectionName));
  sections.forEach((sec) => sec.classList.toggle("active", sec.id === `section-${sectionName}`));

  if (sectionName === "overview") await dashboard.refreshOverview();
  if (sectionName === "reports") await dashboard.refreshReportsTable();
  if (sectionName === "map") await dashboard.refreshMap();
  if (sectionName === "analytics") await dashboard.refreshAnalytics();
  if (sectionName === "settings") await loadModelInfoPanel();
}

async function loadModelInfoPanel() {
  try {
    const info = await fetchModelInfo();
    document.getElementById("modelInfoJson").textContent = JSON.stringify(info, null, 2);
  } catch (err) {
    document.getElementById("modelInfoJson").textContent = `Unable to load model info: ${err.message}`;
  }
}

async function checkSystemHealth() {
  try {
    const health = await fetchHealth();
    if (health.status === "ok" && health.model_loaded) {
      healthBadge.textContent = `Model Ready · ${Object.values(health.classes).join(", ")}`;
      healthBadge.className = "status-pill status-ok";
    } else {
      healthBadge.textContent = "Model Degraded";
      healthBadge.className = "status-pill status-error";
    }
  } catch {
    healthBadge.textContent = "Backend Offline";
    healthBadge.className = "status-pill status-error";
  }
}

// Wire events
navButtons.forEach((btn) => {
  btn.addEventListener("click", () => switchSection(btn.dataset.section));
});

document.getElementById("headerPendingBadge")?.addEventListener("click", async () => {
  await switchSection("live");
  document.getElementById("offlineQueueList")?.scrollIntoView({ behavior: "smooth", block: "center" });
});

document.getElementById("quickStartLiveBtn")?.addEventListener("click", async () => {
  await switchSection("live");
  if (!state.scanning) startScanning();
});

startScanBtn.addEventListener("click", startScanning);
pauseScanBtn.addEventListener("click", togglePauseScanning);
stopScanBtn.addEventListener("click", stopScanning);

autoRegToggle.addEventListener("change", () => {
  settings.autoRegister = autoRegToggle.checked;
  updateAutoRegUI();
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
});

liveConfSlider.addEventListener("input", () => {
  settings.confThreshold = Number(liveConfSlider.value);
  liveConfValue.textContent = settings.confThreshold.toFixed(2);
});

liveConfirmFramesSelect.addEventListener("change", () => {
  settings.confirmFrames = Number(liveConfirmFramesSelect.value);
});

// Manual Upload workflow
manualFileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  if (state.manualPreviewUrl) URL.revokeObjectURL(state.manualPreviewUrl);
  state.manualBlob = file;
  state.manualPreviewUrl = URL.createObjectURL(file);
  state.manualAnnotatedB64 = null;
  state.manualShowingMask = false;

  manualPlaceholder.classList.add("hidden");
  manualPreviewImg.src = state.manualPreviewUrl;
  manualPreviewImg.classList.remove("hidden");
  manualAnalyzeBtn.disabled = false;
  manualSubmitBtn.disabled = false;
  document.getElementById("manualSaveOfflineBtn").disabled = false;
  if (navigator.onLine) {
    await runManualPrediction();
  } else {
    manualResultSummary.textContent = "Offline mode: AI segmentation will run automatically when synced.";
    manualFeedback.textContent = "Offline detected. Tap Save Offline (or Submit Report) to queue locally.";
  }
  manualFileInput.value = "";
});

manualConfSlider.addEventListener("input", () => {
  manualConfValue.textContent = Number(manualConfSlider.value).toFixed(2);
});

async function runManualPrediction() {
  if (!state.manualBlob) return;
  manualFeedback.textContent = "Running YOLOv8 segmentation...";
  manualAnalyzeBtn.disabled = true;
  try {
    const res = await predictImage(state.manualBlob, {
      conf: Number(manualConfSlider.value),
      imgsz: 640,
      privacyBlur: settings.privacyBlur,
    });
    state.manualAnnotatedB64 = res.annotated_image_base64;
    state.manualShowingMask = true;
    manualPreviewImg.src = state.manualAnnotatedB64;
    manualViewMaskBtn.disabled = false;
    manualViewOrigBtn.disabled = false;
    const blurInfo = res.privacy_applied
      ? ` · Blur(faces:${res.faces_blurred}, plates:${res.plates_blurred})`
      : "";
    manualResultSummary.textContent =
      `Detected ${res.pothole_count} pothole(s), ${res.crack_count} crack(s) · Est. Severity: ${res.estimated_severity_level} (${res.estimated_severity_score}/100) · ${res.inference_time_ms} ms${blurInfo}`;
    manualFeedback.textContent = "Segmentation ready. Submit report to save to database.";
  } catch (err) {
    manualFeedback.textContent = err.message;
  } finally {
    manualAnalyzeBtn.disabled = false;
  }
}

manualAnalyzeBtn.addEventListener("click", runManualPrediction);

manualViewMaskBtn.addEventListener("click", () => {
  if (!state.manualAnnotatedB64) return;
  state.manualShowingMask = true;
  manualPreviewImg.src = state.manualAnnotatedB64;
  manualViewMaskBtn.classList.add("active");
  manualViewOrigBtn.classList.remove("active");
});

manualViewOrigBtn.addEventListener("click", () => {
  if (!state.manualPreviewUrl) return;
  state.manualShowingMask = false;
  manualPreviewImg.src = state.manualPreviewUrl;
  manualViewOrigBtn.classList.add("active");
  manualViewMaskBtn.classList.remove("active");
});

manualGetGpsBtn.addEventListener("click", async () => {
  try {
    await geo.startWatching();
  } catch (err) {
    manualFeedback.textContent = err.message;
  }
});

async function queueCurrentReportOffline(reasonMsg = "") {
  if (!state.manualBlob) return;
  let coords;
  try {
    coords = geo.getManualCoordinates();
  } catch (err) {
    manualFeedback.textContent = err.message;
    return;
  }

  const clientReportId = generateClientReportId();
  const damageHint = document.getElementById("manualDamageHint")?.value || "unspecified";
  const record = {
    client_report_id: clientReportId,
    damage_type: damageHint,
    imageBlob: state.manualBlob,
    latitude: coords.latitude,
    longitude: coords.longitude,
    gps_accuracy_m: coords.gpsAccuracyM,
    location_source: coords.locationSource,
    location_status: coords.latitude !== null ? "captured" : "awaiting_location",
    notes: manualNotesInput.value.trim(),
    conf: Number(manualConfSlider.value),
    privacy_blur: settings.privacyBlur,
    created_at: new Date().toISOString(),
    sync_status: "pending",
    error_message: null,
    server_report_id: null,
  };

  await saveOfflineReport(record);
  manualNotesInput.value = "";
  const gpsNotice = coords.latitude === null
    ? " GPS unavailable — saved as awaiting location (no coordinates invented)."
    : "";
  manualFeedback.textContent = `${reasonMsg ? `${reasonMsg} ` : ""}Queued offline (${clientReportId}) — pending sync, not yet submitted to server.${gpsNotice}`;

  if ("serviceWorker" in navigator && "SyncManager" in window) {
    try {
      const reg = await navigator.serviceWorker.ready;
      await reg.sync.register("beram-sync-reports");
    } catch {
      // Foreground online listener fallback handles sync reliably.
    }
  }
  await renderOfflineQueue();
}

document.getElementById("manualSaveOfflineBtn")?.addEventListener("click", () => {
  queueCurrentReportOffline("Saved locally in IndexedDB.");
});

manualSubmitBtn.addEventListener("click", async () => {
  if (!state.manualBlob) return;
  let coords;
  try {
    coords = geo.getManualCoordinates();
  } catch (err) {
    manualFeedback.textContent = err.message;
    return;
  }

  if (!navigator.onLine) {
    await queueCurrentReportOffline("Device is offline.");
    return;
  }

  manualSubmitBtn.disabled = true;
  manualFeedback.textContent = "Submitting report to database...";
  const clientReportId = generateClientReportId();
  try {
    const report = await createManualReport({
      imageBlob: state.manualBlob,
      latitude: coords.latitude,
      longitude: coords.longitude,
      gpsAccuracyM: coords.gpsAccuracyM,
      locationSource: coords.locationSource,
      notes: manualNotesInput.value.trim(),
      conf: Number(manualConfSlider.value),
      privacyBlur: settings.privacyBlur,
      clientReportId,
      source: "manual_upload",
    });
    manualNotesInput.value = "";
    manualFeedback.textContent =
      `Saved Report #${report.id} (${report.damage_type}, ${report.location_status}).`;
    dashboard.refreshOverview();
  } catch (err) {
    if (!navigator.onLine || err instanceof TypeError) {
      await queueCurrentReportOffline("Network unavailable during upload.");
    } else {
      manualFeedback.textContent = err.message;
    }
  } finally {
    manualSubmitBtn.disabled = false;
  }
});

// Offline Queue Rendering & Synchronization
let syncInProgress = false;

async function syncSingleOfflineItem(item) {
  try {
    const report = await createManualReport({
      imageBlob: item.imageBlob,
      latitude: item.latitude,
      longitude: item.longitude,
      gpsAccuracyM: item.gps_accuracy_m,
      locationSource: item.location_source,
      notes: item.notes,
      conf: item.conf || settings.confThreshold,
      privacyBlur: item.privacy_blur ?? settings.privacyBlur,
      clientReportId: item.client_report_id,
      source: "offline_sync",
      preferredDamageType: item.damage_type,
    });
    await updateOfflineReport(item.client_report_id, {
      sync_status: "synced",
      error_message: null,
      server_report_id: report.id,
    });
    pushToast(`Synced offline report -> Server Report #${report.id}`, "success");
    return true;
  } catch (err) {
    await updateOfflineReport(item.client_report_id, {
      sync_status: "failed",
      error_message: err.message || "Sync failed",
    });
    return false;
  }
}

async function syncPendingReports() {
  if (syncInProgress || !navigator.onLine) return;
  syncInProgress = true;
  try {
    const items = await listOfflineReports();
    const toSync = items.filter((i) => i.sync_status === "pending" || i.sync_status === "failed");
    if (!toSync.length) return;

    let syncedAny = false;
    for (const item of toSync) {
      const ok = await syncSingleOfflineItem(item);
      if (ok) syncedAny = true;
    }
    await renderOfflineQueue();
    if (syncedAny) {
      dashboard.refreshOverview();
    }
  } finally {
    syncInProgress = false;
  }
}

async function renderOfflineQueue() {
  const container = document.getElementById("offlineQueueList");
  const pendingBadge = document.getElementById("headerPendingBadge");
  if (!container) return;

  let items = [];
  try {
    items = await listOfflineReports();
  } catch {
    container.innerHTML = `<div class="muted-note">IndexedDB offline queue unavailable.</div>`;
    return;
  }

  const pendingCount = items.filter((i) => i.sync_status === "pending" || i.sync_status === "failed").length;
  if (pendingBadge) {
    pendingBadge.textContent = `Pending Sync: ${pendingCount}`;
    pendingBadge.className = `status-pill ${pendingCount > 0 ? "status-error" : ""}`.trim();
  }

  container.innerHTML = "";
  if (!items.length) {
    container.innerHTML = `<div class="muted-note">No offline reports queued.</div>`;
    return;
  }

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "offline-item";
    const thumb = document.createElement("img");
    thumb.alt = "Offline capture";
    if (item.imageBlob) {
      thumb.src = URL.createObjectURL(item.imageBlob);
    }

    const body = document.createElement("div");
    body.className = "offline-item-body";
    const statusLabel =
      item.sync_status === "synced"
        ? `Synced (#${item.server_report_id})`
        : item.sync_status === "failed"
          ? `Failed: ${item.error_message || "Retry needed"}`
          : "Pending Sync";
    const gpsText = item.latitude !== null ? `${item.latitude.toFixed(4)}, ${item.longitude.toFixed(4)}` : "Awaiting Location";

    const title = document.createElement("div");
    title.innerHTML = `<strong>${item.damage_type}</strong> · <span class="badge ${
      item.sync_status === "synced" ? "badge-resolved" : item.sync_status === "failed" ? "badge-rejected" : "badge-pending"
    }">${statusLabel}</span>`;
    const sub = document.createElement("div");
    sub.className = "muted-note";
    sub.textContent = `${gpsText} · ${new Date(item.created_at).toLocaleString()}`;
    body.append(title, sub);

    row.append(thumb, body);

    if (item.sync_status !== "synced") {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "btn btn-small btn-primary";
      retryBtn.textContent = "Retry";
      retryBtn.addEventListener("click", async () => {
        retryBtn.disabled = true;
        await syncSingleOfflineItem(item);
        await renderOfflineQueue();
        dashboard.refreshOverview();
      });
      row.appendChild(retryBtn);
    }

    container.appendChild(row);
  });
}

document.getElementById("syncQueueNowBtn")?.addEventListener("click", syncPendingReports);
document.getElementById("clearSyncedBtn")?.addEventListener("click", async () => {
  await clearSyncedOfflineReports();
  await renderOfflineQueue();
});

function updateNetworkBadge() {
  const badge = document.getElementById("headerNetworkBadge");
  if (!badge) return;
  if (navigator.onLine) {
    badge.textContent = "Online";
    badge.className = "status-pill status-ok";
  } else {
    badge.textContent = "Offline Mode";
    badge.className = "status-pill status-error";
  }
}

window.addEventListener("online", () => {
  updateNetworkBadge();
  checkSystemHealth();
  syncPendingReports();
});
window.addEventListener("offline", updateNetworkBadge);

if ("serviceWorker" in navigator) {
  navigator.serviceWorker
    .register("/sw.js", { scope: "/" })
    .catch(() => {
      // Service worker registration non-fatal if restricted in browser environment
    });
  navigator.serviceWorker.addEventListener("message", (event) => {
    if (event.data?.type === "BERAM_TRIGGER_SYNC") {
      syncPendingReports();
    }
  });
}

// Reports & Map filter events
["repTypeFilter", "repStatusFilter", "repSourceFilter", "repSortBy", "repSortDir"].forEach((id) => {
  document.getElementById(id)?.addEventListener("change", () => dashboard.refreshReportsTable());
});
document.getElementById("repSearchBtn")?.addEventListener("click", () => dashboard.refreshReportsTable());
document.getElementById("repRefreshBtn")?.addEventListener("click", () => dashboard.refreshReportsTable());
document.getElementById("mapApplyBtn")?.addEventListener("click", () => dashboard.refreshMap());
["mapTypeFilter", "mapSeverityFilter", "mapStatusFilter", "mapToggleClusters", "mapToggleMarkers"].forEach((id) => {
  document.getElementById(id)?.addEventListener("change", () => dashboard.refreshMap());
});
document.getElementById("overviewRefreshBtn")?.addEventListener("click", () => dashboard.refreshOverview());
document.getElementById("analyticsRefreshBtn")?.addEventListener("click", () => dashboard.refreshAnalytics());

// Settings save
document.getElementById("saveSettingsBtn")?.addEventListener("click", () => {
  settings.confThreshold = Number(document.getElementById("setConfInput").value);
  settings.confirmFrames = Number(document.getElementById("setConfirmInput").value);
  settings.autoRegister = document.getElementById("setAutoRegInput").checked;
  settings.privacyBlur = document.getElementById("setPrivacyBlurInput").checked;
  settings.liveImgSize = Number(document.getElementById("setImgSizeInput").value);
  settings.jpegQuality = Number(document.getElementById("setJpegQualityInput").value);
  settings.duplicateRadiusM = Number(document.getElementById("setDupRadiusInput").value);
  settings.duplicateWindowS = Number(document.getElementById("setDupWindowInput").value);
  localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
  syncSettingsControls();
  document.getElementById("settingsSaveMsg").textContent = "Settings saved.";
});

// Initialize app
syncSettingsControls();
updateNetworkBadge();
checkSystemHealth();
dashboard.refreshOverview();
renderOfflineQueue().then(() => syncPendingReports());
