/**
 * Dashboard KPIs, Leaflet interactive map, damage filters, and submitted report cards.
 */

import { deleteReport, fetchReports, fetchStats } from "./api.js";

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function formatDate(isoStr) {
  try {
    return new Date(isoStr).toLocaleString();
  } catch {
    return isoStr;
  }
}

export class DashboardController {
  constructor({
    kpiTotalEl,
    kpiPotholesEl,
    kpiCracksEl,
    kpiGeotaggedEl,
    reportsCountEl,
    reportsGridEl,
    mapEl,
    mapFallbackEl,
  }) {
    this.kpiTotalEl = kpiTotalEl;
    this.kpiPotholesEl = kpiPotholesEl;
    this.kpiCracksEl = kpiCracksEl;
    this.kpiGeotaggedEl = kpiGeotaggedEl;
    this.reportsCountEl = reportsCountEl;
    this.reportsGridEl = reportsGridEl;
    this.mapEl = mapEl;
    this.mapFallbackEl = mapFallbackEl;

    this.activeFilter = "all";
    this.map = null;
    this.markersLayer = null;
  }

  initMap() {
    if (this.map) {
      setTimeout(() => this.map.invalidateSize(), 100);
      return;
    }

    if (typeof window.L === "undefined") {
      this.mapFallbackEl.classList.remove("hidden");
      this.mapEl.classList.add("hidden");
      return;
    }

    this.map = window.L.map(this.mapEl).setView([20.5937, 78.9629], 4);
    const tileLayer = window.L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 19,
    });
    tileLayer.on("tileerror", () => {
      this.mapFallbackEl.classList.remove("hidden");
    });
    tileLayer.addTo(this.map);

    this.markersLayer = window.L.layerGroup().addTo(this.map);
  }

  async refresh(filter = this.activeFilter) {
    this.activeFilter = filter;
    const [stats, listData] = await Promise.all([
      fetchStats(filter),
      fetchReports(filter),
    ]);

    this.kpiTotalEl.textContent = String(stats.total_reports);
    this.kpiPotholesEl.textContent = String(stats.pothole_count);
    this.kpiCracksEl.textContent = String(stats.crack_count);
    this.kpiGeotaggedEl.textContent = String(stats.geotagged_reports);

    this.reportsCountEl.textContent = `${listData.count} report${listData.count === 1 ? "" : "s"}`;
    this.renderReports(listData.reports);
    this.renderMapMarkers(listData.reports);
  }

  renderMapMarkers(reports) {
    if (!this.map || !this.markersLayer) return;
    this.markersLayer.clearLayers();

    const geotagged = reports.filter(
      (r) => typeof r.latitude === "number" && typeof r.longitude === "number"
    );
    if (geotagged.length === 0) return;

    const bounds = [];
    geotagged.forEach((report) => {
      const color = report.pothole_count > 0
        ? "#ef4444"
        : report.crack_count > 0
          ? "#f59e0b"
          : "#64748b";

      const marker = window.L.circleMarker([report.latitude, report.longitude], {
        radius: 9,
        color: "#ffffff",
        weight: 2,
        fillColor: color,
        fillOpacity: 0.9,
      });

      const popupHtml = `
        <div style="min-width:190px">
          <strong>Report #${report.id}</strong><br/>
          <small>${escapeHtml(formatDate(report.created_at))}</small><br/>
          <span>Potholes: <b>${report.pothole_count}</b> | Cracks: <b>${report.crack_count}</b></span>
          ${report.notes ? `<p style="margin:4px 0 0;font-size:12px">${escapeHtml(report.notes)}</p>` : ""}
          <img src="${escapeHtml(report.annotated_image_url)}" alt="Segmented damage" />
        </div>
      `;
      marker.bindPopup(popupHtml);
      marker.addTo(this.markersLayer);
      bounds.push([report.latitude, report.longitude]);
    });

    if (bounds.length === 1) {
      this.map.setView(bounds[0], 15);
    } else if (bounds.length > 1) {
      this.map.fitBounds(bounds, { padding: [30, 30] });
    }
  }

  renderReports(reports) {
    this.reportsGridEl.innerHTML = "";
    if (!reports.length) {
      const empty = document.createElement("div");
      empty.className = "card placeholder-box";
      empty.textContent = "No reports match the selected filter yet.";
      this.reportsGridEl.appendChild(empty);
      return;
    }

    reports.forEach((report) => {
      const card = document.createElement("article");
      card.className = "report-card";

      const media = document.createElement("div");
      media.className = "report-card-media";

      const img = document.createElement("img");
      img.src = report.annotated_image_url;
      img.alt = `Report #${report.id} segmentation`;
      let showingSegmented = true;

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "report-img-toggle";
      toggleBtn.textContent = "Mask";
      toggleBtn.addEventListener("click", () => {
        showingSegmented = !showingSegmented;
        img.src = showingSegmented ? report.annotated_image_url : report.original_image_url;
        toggleBtn.textContent = showingSegmented ? "Mask" : "Original";
      });

      media.append(img, toggleBtn);

      const body = document.createElement("div");
      body.className = "report-card-body";

      const meta = document.createElement("div");
      meta.className = "report-meta";
      const idSpan = document.createElement("span");
      idSpan.textContent = `Report #${report.id}`;
      const timeSpan = document.createElement("span");
      timeSpan.textContent = formatDate(report.created_at);
      meta.append(idSpan, timeSpan);

      const badges = document.createElement("div");
      badges.className = "summary-strip";

      const potholeBadge = document.createElement("span");
      potholeBadge.className = "badge badge-pothole";
      potholeBadge.textContent = `Pothole: ${report.pothole_count}`;

      const crackBadge = document.createElement("span");
      crackBadge.className = "badge badge-crack";
      crackBadge.textContent = `Crack: ${report.crack_count}`;

      badges.append(potholeBadge, crackBadge);

      const coords = document.createElement("div");
      coords.className = "muted-note";
      coords.textContent = report.latitude !== null && report.longitude !== null
        ? `Location (${report.location_source}): ${report.latitude.toFixed(5)}, ${report.longitude.toFixed(5)}`
        : "Location: Not attached";

      body.append(meta, badges, coords);

      if (report.notes) {
        const notesP = document.createElement("p");
        notesP.className = "report-notes";
        notesP.textContent = report.notes;
        body.appendChild(notesP);
      }

      const actions = document.createElement("div");
      actions.className = "report-card-actions";

      const confInfo = document.createElement("span");
      confInfo.className = "muted-note";
      confInfo.textContent = `Conf >= ${(report.confidence_threshold * 100).toFixed(0)}%`;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-small btn-danger";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        delBtn.disabled = true;
        try {
          await deleteReport(report.id);
          await this.refresh();
        } catch {
          delBtn.disabled = false;
        }
      });

      actions.append(confInfo, delBtn);
      body.appendChild(actions);

      card.append(media, body);
      this.reportsGridEl.appendChild(card);
    });
  }
}
