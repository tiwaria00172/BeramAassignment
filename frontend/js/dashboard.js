/**
 * Overview KPIs, Reports Admin Table/Cards, Leaflet Map, Analytics Charts, and Inspect Modal.
 */

import {
  deleteReport,
  fetchAnalyticsSummary,
  fetchDamageDistribution,
  fetchReport,
  fetchReports,
  fetchRoadHealthMap,
  updateReport,
} from "./api.js";

const HEALTH_HEX = {
  green: "#22c55e",
  yellow: "#eab308",
  orange: "#f97316",
  red: "#ef4444",
};

function severityToHex(level) {
  switch ((level || "").toLowerCase()) {
    case "critical":
      return HEALTH_HEX.red;
    case "high":
      return HEALTH_HEX.orange;
    case "moderate":
      return HEALTH_HEX.yellow;
    default:
      return HEALTH_HEX.green;
  }
}

const STATUS_OPTIONS = ["Pending Review", "Verified", "Resolved", "Rejected"];

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function formatTime(isoStr) {
  try {
    return new Date(isoStr).toLocaleString();
  } catch {
    return isoStr || "-";
  }
}

function statusBadgeClass(status) {
  switch (status) {
    case "Verified":
      return "badge-verified";
    case "Resolved":
      return "badge-resolved";
    case "Rejected":
      return "badge-rejected";
    default:
      return "badge-pending";
  }
}

export class DashboardController {
  constructor() {
    this.map = null;
    this.markersLayer = null;
    this.modalReportId = null;
    this.modalShowingAnnotated = true;
    this._bindModalEvents();
  }

  _bindModalEvents() {
    const modal = document.getElementById("reportModal");
    const closeBtn = document.getElementById("closeModalBtn");
    const toggleImgBtn = document.getElementById("modalToggleImgBtn");
    const saveBtn = document.getElementById("modalSaveBtn");
    const deleteBtn = document.getElementById("modalDeleteBtn");

    closeBtn?.addEventListener("click", () => modal.classList.add("hidden"));
    modal?.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.add("hidden");
    });

    toggleImgBtn?.addEventListener("click", () => {
      const img = document.getElementById("modalImage");
      this.modalShowingAnnotated = !this.modalShowingAnnotated;
      img.src = this.modalShowingAnnotated ? img.dataset.annotated : img.dataset.original;
      toggleImgBtn.textContent = this.modalShowingAnnotated ? "Show Original" : "Show Segmentation Mask";
    });

    saveBtn?.addEventListener("click", async () => {
      if (!this.modalReportId) return;
      const status = document.getElementById("modalStatusSelect").value;
      const notes = document.getElementById("modalNotesInput").value;
      const latRaw = document.getElementById("modalLatInput").value.trim();
      const lngRaw = document.getElementById("modalLngInput").value.trim();

      const payload = { status, notes };
      if (latRaw && lngRaw) {
        payload.latitude = Number(latRaw);
        payload.longitude = Number(lngRaw);
      }

      saveBtn.disabled = true;
      try {
        await updateReport(this.modalReportId, payload);
        modal.classList.add("hidden");
        await Promise.all([this.refreshOverview(), this.refreshReportsTable(), this.refreshMap()]);
      } finally {
        saveBtn.disabled = false;
      }
    });

    deleteBtn?.addEventListener("click", async () => {
      if (!this.modalReportId) return;
      deleteBtn.disabled = true;
      try {
        await deleteReport(this.modalReportId);
        modal.classList.add("hidden");
        await Promise.all([
          this.refreshOverview(),
          this.refreshReportsTable(),
          this.refreshMap(),
          this.refreshAnalytics(),
        ]);
      } finally {
        deleteBtn.disabled = false;
      }
    });
  }

  async openReportModal(reportId) {
    const report = await fetchReport(reportId);
    this.modalReportId = report.id;
    this.modalShowingAnnotated = true;

    document.getElementById("modalTitle").textContent = `Report #${report.id} · ${report.damage_type.toUpperCase()}`;
    const img = document.getElementById("modalImage");
    img.dataset.annotated = report.annotated_image_url;
    img.dataset.original = report.original_image_url;
    img.src = report.annotated_image_url;
    document.getElementById("modalToggleImgBtn").textContent = "Show Original";

    document.getElementById("modalMeta").innerHTML = `
      <div><strong>Damage Type:</strong> ${escapeHtml(report.damage_type)} (${(report.confidence * 100).toFixed(1)}%)</div>
      <div><strong>Estimated Severity (Not Ground Truth):</strong> ${escapeHtml(report.estimated_severity_level)} (${report.estimated_severity_score}/100 · Mask coverage: ${report.severity_coverage_pct ?? 0}%)</div>
      ${report.severity_basis ? `<div class="muted-note">${escapeHtml(report.severity_basis)}</div>` : ""}
      <div><strong>Source:</strong> ${escapeHtml(report.source)} · <strong>Observations:</strong> ${report.observation_count}</div>
      <div><strong>First Seen:</strong> ${escapeHtml(formatTime(report.created_at))}</div>
      <div><strong>Last Observed:</strong> ${escapeHtml(formatTime(report.last_observed_at))}</div>
      <div><strong>Location Status:</strong> ${escapeHtml(report.location_status)}</div>
      <div><strong>Privacy Protection:</strong> ${report.privacy_applied ? `Blurred (faces: ${report.faces_blurred}, plates: ${report.plates_blurred})` : "Disabled"}</div>
      ${report.privacy_note ? `<div class="muted-note">${escapeHtml(report.privacy_note)}</div>` : ""}
    `;

    document.getElementById("modalStatusSelect").value = report.status;
    document.getElementById("modalNotesInput").value = report.notes || "";
    document.getElementById("modalLatInput").value = report.latitude !== null ? String(report.latitude) : "";
    document.getElementById("modalLngInput").value = report.longitude !== null ? String(report.longitude) : "";

    document.getElementById("reportModal").classList.remove("hidden");
  }

  async refreshOverview() {
    const summary = await fetchAnalyticsSummary();
    document.getElementById("ovTotalReports").textContent = String(summary.total_reports);
    document.getElementById("ovPotholes").textContent = String(summary.unique_potholes);
    document.getElementById("ovCracks").textContent = String(summary.unique_cracks);
    document.getElementById("ovPending").textContent = String(summary.pending_review_count);
    document.getElementById("ovVerified").textContent = String(summary.verified_count);
    document.getElementById("ovResolved").textContent = String(summary.resolved_count);
    document.getElementById("ovAwaitingLoc").textContent = String(summary.awaiting_location_count);

    const recentEl = document.getElementById("overviewRecentList");
    recentEl.innerHTML = "";
    if (!summary.recent_reports.length) {
      recentEl.innerHTML = `<div class="empty-state">No road damage reports registered yet. Start Live Monitoring or upload an image.</div>`;
      return;
    }

    summary.recent_reports.forEach((report) => {
      const card = document.createElement("div");
      card.className = "recent-item";
      card.innerHTML = `
        <img src="${escapeHtml(report.annotated_image_url)}" alt="Report ${report.id}" />
        <div class="recent-info">
          <div class="recent-title">
            <strong>#${report.id} · ${escapeHtml(report.damage_type)}</strong>
            <span class="badge ${statusBadgeClass(report.status)}">${escapeHtml(report.status)}</span>
          </div>
          <div class="muted-note">
            Conf ${(report.confidence * 100).toFixed(1)}% · Obs ${report.observation_count} · ${escapeHtml(report.source)}
          </div>
          <div class="muted-note">
            ${report.latitude !== null ? `${report.latitude.toFixed(5)}, ${report.longitude.toFixed(5)}` : "Awaiting Location"} · ${escapeHtml(formatTime(report.created_at))}
          </div>
        </div>
      `;
      card.addEventListener("click", () => this.openReportModal(report.id));
      recentEl.appendChild(card);
    });
  }

  async refreshReportsTable() {
    const params = {
      q: document.getElementById("repSearchInput")?.value.trim() || "",
      damage_type: document.getElementById("repTypeFilter")?.value || "all",
      status: document.getElementById("repStatusFilter")?.value || "all",
      source: document.getElementById("repSourceFilter")?.value || "all",
      sort_by: document.getElementById("repSortBy")?.value || "created_at",
      sort_dir: document.getElementById("repSortDir")?.value || "desc",
    };

    const data = await fetchReports(params);
    document.getElementById("repCountLabel").textContent = `${data.count} report${data.count === 1 ? "" : "s"}`;

    const tbody = document.getElementById("reportsTableBody");
    const mobileCards = document.getElementById("reportsMobileCards");
    tbody.innerHTML = "";
    mobileCards.innerHTML = "";

    if (!data.reports.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="empty-cell">No reports match the current filters.</td></tr>`;
      mobileCards.innerHTML = `<div class="empty-state">No reports match the current filters.</div>`;
      return;
    }

    data.reports.forEach((report) => {
      const coordsStr = report.latitude !== null && report.longitude !== null
        ? `${report.latitude.toFixed(5)}, ${report.longitude.toFixed(5)}`
        : "Awaiting Location";

      // Desktop table row
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>#${report.id}</td>
        <td><img class="table-thumb" src="${escapeHtml(report.annotated_image_url)}" alt="Report ${report.id}" /></td>
        <td><span class="badge ${report.damage_type === "pothole" ? "badge-pothole" : report.damage_type === "crack" ? "badge-crack" : "badge-neutral"}">${escapeHtml(report.damage_type)}</span></td>
        <td>${(report.confidence * 100).toFixed(1)}%</td>
        <td class="mono-cell">${escapeHtml(coordsStr)}</td>
        <td>${escapeHtml(formatTime(report.created_at))}</td>
        <td>${report.observation_count}</td>
        <td></td>
        <td></td>
      `;

      const statusCell = tr.children[7];
      const select = document.createElement("select");
      select.className = "inline-select";
      STATUS_OPTIONS.forEach((opt) => {
        const optionEl = document.createElement("option");
        optionEl.value = opt;
        optionEl.textContent = opt;
        optionEl.selected = opt === report.status;
        select.appendChild(optionEl);
      });
      select.addEventListener("change", async () => {
        await updateReport(report.id, { status: select.value });
        await this.refreshOverview();
      });
      statusCell.appendChild(select);

      const actionCell = tr.children[8];
      const inspectBtn = document.createElement("button");
      inspectBtn.type = "button";
      inspectBtn.className = "btn btn-small btn-secondary";
      inspectBtn.textContent = "Inspect";
      inspectBtn.addEventListener("click", () => this.openReportModal(report.id));
      actionCell.appendChild(inspectBtn);

      tr.querySelector(".table-thumb").addEventListener("click", () => this.openReportModal(report.id));
      tbody.appendChild(tr);

      // Mobile card
      const mCard = document.createElement("article");
      mCard.className = "mobile-report-card";
      mCard.innerHTML = `
        <img src="${escapeHtml(report.annotated_image_url)}" alt="Report ${report.id}" />
        <div class="mobile-card-body">
          <div class="recent-title">
            <strong>#${report.id} · ${escapeHtml(report.damage_type)} (${(report.confidence * 100).toFixed(1)}%)</strong>
            <span class="badge ${statusBadgeClass(report.status)}">${escapeHtml(report.status)}</span>
          </div>
          <div class="muted-note">Obs: ${report.observation_count} · ${escapeHtml(report.source)}</div>
          <div class="muted-note">${escapeHtml(coordsStr)} · ${escapeHtml(formatTime(report.created_at))}</div>
        </div>
      `;
      const mActions = document.createElement("div");
      mActions.className = "mobile-card-actions";
      const mSelect = select.cloneNode(true);
      mSelect.value = report.status;
      mSelect.addEventListener("change", async () => {
        await updateReport(report.id, { status: mSelect.value });
        await this.refreshOverview();
      });
      const mInspect = document.createElement("button");
      mInspect.type = "button";
      mInspect.className = "btn btn-small btn-primary";
      mInspect.textContent = "Inspect";
      mInspect.addEventListener("click", () => this.openReportModal(report.id));
      mActions.append(mSelect, mInspect);
      mCard.querySelector(".mobile-card-body").appendChild(mActions);
      mobileCards.appendChild(mCard);
    });
  }

  initMap() {
    const mapEl = document.getElementById("damageMap");
    const fallbackEl = document.getElementById("mapFallback");
    if (this.map) {
      setTimeout(() => this.map.invalidateSize(), 120);
      return;
    }
    if (typeof window.L === "undefined") {
      fallbackEl.classList.remove("hidden");
      mapEl.classList.add("hidden");
      return;
    }

    this.map = window.L.map(mapEl).setView([20.5937, 78.9629], 5);
    const tiles = window.L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    });
    tiles.on("tileerror", () => fallbackEl.classList.remove("hidden"));
    tiles.addTo(this.map);
    this.clustersLayer = window.L.layerGroup().addTo(this.map);
    this.markersLayer = window.L.layerGroup().addTo(this.map);
  }

  async refreshMap() {
    this.initMap();
    const damageType = document.getElementById("mapTypeFilter")?.value || "all";
    const severity = document.getElementById("mapSeverityFilter")?.value || "all";
    const status = document.getElementById("mapStatusFilter")?.value || "all";
    const dateFromRaw = document.getElementById("mapDateFrom")?.value;
    const dateToRaw = document.getElementById("mapDateTo")?.value;
    const showClusters = document.getElementById("mapToggleClusters")?.checked ?? true;
    const showMarkers = document.getElementById("mapToggleMarkers")?.checked ?? true;

    const params = { damage_type: damageType, severity, status };
    if (dateFromRaw) params.date_from = `${dateFromRaw}T00:00:00Z`;
    if (dateToRaw) params.date_to = `${dateToRaw}T23:59:59Z`;

    const data = await fetchRoadHealthMap(params);
    const geotagged = data.reports || [];
    const clusters = data.clusters || [];

    document.getElementById("mapStatsLabel").textContent =
      `Showing ${geotagged.length} geotagged report(s) in ${clusters.length} zone(s) · ${data.awaiting_location_count} awaiting location`;

    if (!this.map || !this.markersLayer || !this.clustersLayer) return;
    this.map.invalidateSize();
    this.clustersLayer.clearLayers();
    this.markersLayer.clearLayers();
    if (!geotagged.length) return;

    const bounds = [];

    if (showClusters) {
      clusters.forEach((cluster) => {
        const hex = HEALTH_HEX[cluster.health_color] || HEALTH_HEX.green;
        const zone = window.L.circle([cluster.latitude, cluster.longitude], {
          radius: cluster.radius_m || 50,
          color: hex,
          weight: 2,
          fillColor: hex,
          fillOpacity: 0.25,
        });
        zone.bindPopup(`
          <div style="min-width:190px">
            <strong>Road Health Zone #${cluster.cluster_id} (${escapeHtml(cluster.density_level)} Density)</strong><br/>
            <span style="font-size:12px">Reports: <b>${cluster.report_count}</b> · Observations: <b>${cluster.total_observations}</b></span><br/>
            <span style="font-size:12px">Potholes: <b>${cluster.pothole_count}</b> · Cracks: <b>${cluster.crack_count}</b></span><br/>
            <span style="font-size:12px">Avg Est. Severity: <b>${cluster.avg_severity_score}/100</b> (Max: ${escapeHtml(cluster.max_severity_level)})</span><br/>
            <span style="font-size:11px;color:#475569">${cluster.latitude.toFixed(5)}, ${cluster.longitude.toFixed(5)}</span>
          </div>
        `);
        zone.addTo(this.clustersLayer);
        bounds.push([cluster.latitude, cluster.longitude]);
      });
    }

    if (showMarkers) {
      geotagged.forEach((report) => {
        const fillColor = severityToHex(report.estimated_severity_level);
        const marker = window.L.circleMarker([report.latitude, report.longitude], {
          radius: report.damage_type === "pothole" ? 9 : 7,
          color: "#ffffff",
          weight: 2,
          fillColor,
          fillOpacity: 0.94,
        });

        const popupEl = document.createElement("div");
        popupEl.style.minWidth = "210px";
        popupEl.innerHTML = `
          <strong>Report #${report.id} · ${escapeHtml(report.damage_type.toUpperCase())}</strong><br/>
          <span style="font-size:12px">Est. Severity: <b>${escapeHtml(report.estimated_severity_level)} (${report.estimated_severity_score}/100)</b></span><br/>
          <span style="font-size:12px">Conf: <b>${(report.confidence * 100).toFixed(1)}%</b> · Obs: <b>${report.observation_count}</b></span><br/>
          <span style="font-size:12px">Status: <b>${escapeHtml(report.status)}</b></span><br/>
          <span style="font-size:11px;color:#475569">${report.latitude.toFixed(5)}, ${report.longitude.toFixed(5)}</span><br/>
          <span style="font-size:11px;color:#475569">${escapeHtml(formatTime(report.created_at))}</span>
          <img src="${escapeHtml(report.annotated_image_url)}" alt="Report ${report.id}" style="width:100%;max-width:210px;border-radius:6px;margin-top:6px;display:block;" />
        `;
        const inspectBtn = document.createElement("button");
        inspectBtn.type = "button";
        inspectBtn.textContent = "Inspect / Update Status";
        inspectBtn.style.cssText =
          "margin-top:6px;width:100%;padding:6px 8px;border:none;border-radius:6px;background:#2563eb;color:#fff;font-weight:600;cursor:pointer;";
        inspectBtn.addEventListener("click", () => this.openReportModal(report.id));
        popupEl.appendChild(inspectBtn);

        marker.bindPopup(popupEl);
        marker.addTo(this.markersLayer);
        bounds.push([report.latitude, report.longitude]);
      });
    }

    if (bounds.length === 1) {
      this.map.setView(bounds[0], 15);
    } else if (bounds.length > 1) {
      this.map.fitBounds(bounds, { padding: [32, 32] });
      setTimeout(() => {
        this.map?.invalidateSize();
        this.map?.fitBounds(bounds, { padding: [32, 32] });
      }, 150);
    }
  }

  async refreshAnalytics() {
    const dist = await fetchDamageDistribution();
    this._renderBarGroup("chartDamageType", dist.by_damage_type, {
      pothole: "#ef4444",
      crack: "#f59e0b",
      none: "#64748b",
    });
    this._renderBarGroup("chartStatus", dist.by_status, {
      "Pending Review": "#f59e0b",
      Verified: "#3b82f6",
      Resolved: "#10b981",
      Rejected: "#ef4444",
    });
    this._renderBarGroup("chartSource", dist.by_source, {
      live_camera: "#10b981",
      manual_upload: "#3b82f6",
    });
    this._renderBarGroup("chartDate", dist.by_date, {});
  }

  _renderBarGroup(containerId, items, colorMap) {
    const container = document.getElementById(containerId);
    container.innerHTML = "";
    if (!items.length) {
      container.innerHTML = `<div class="muted-note">No data recorded yet.</div>`;
      return;
    }
    const maxVal = Math.max(...items.map((i) => i.count), 1);
    items.forEach((item) => {
      const pct = Math.round((item.count / maxVal) * 100);
      const color = colorMap[item.label] || "#3b82f6";
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <div class="bar-label">
          <span>${escapeHtml(item.label)}</span>
          <strong>${item.count}</strong>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${pct}%;background:${color}"></div>
        </div>
      `;
      container.appendChild(row);
    });
  }
}
