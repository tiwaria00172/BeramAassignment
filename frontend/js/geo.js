/**
 * Browser Geolocation API tracking (real coordinates only; never fabricated).
 */

export class GeoTracker {
  constructor({ headerBadgeEl, liveCoordsEl, manualLatEl, manualLngEl, manualStatusEl }) {
    this.headerBadgeEl = headerBadgeEl;
    this.liveCoordsEl = liveCoordsEl;
    this.manualLatEl = manualLatEl;
    this.manualLngEl = manualLngEl;
    this.manualStatusEl = manualStatusEl;

    this.watchId = null;
    this.latitude = null;
    this.longitude = null;
    this.accuracyM = null;
    this.source = "none";
    this.stateLabel = "Idle";
  }

  startWatching() {
    if (!navigator.geolocation) {
      this.stateLabel = "Unavailable";
      this._render();
      return Promise.reject(new Error("Geolocation API is not supported by this browser."));
    }

    this.stateLabel = "Requesting...";
    this._render();

    return new Promise((resolve, reject) => {
      let settled = false;
      this.stopWatching();

      this.watchId = navigator.geolocation.watchPosition(
        (pos) => {
          this.latitude = Number(pos.coords.latitude.toFixed(6));
          this.longitude = Number(pos.coords.longitude.toFixed(6));
          this.accuracyM = pos.coords.accuracy ? Math.round(pos.coords.accuracy) : null;
          this.source = "gps";
          this.stateLabel = "Locked";
          if (this.manualLatEl && !this.manualLatEl.value) {
            this.manualLatEl.value = String(this.latitude);
            this.manualLngEl.value = String(this.longitude);
          }
          this._render();
          if (!settled) {
            settled = true;
            resolve(this.getLiveCoordinates());
          }
        },
        (err) => {
          this.latitude = null;
          this.longitude = null;
          this.accuracyM = null;
          this.source = "none";
          this.stateLabel = err.code === 1 ? "Permission Denied" : "Signal Unavailable";
          this._render();
          if (!settled) {
            settled = true;
            reject(
              new Error(
                err.code === 1
                  ? "GPS permission denied. Reports will be marked Awaiting Location."
                  : "GPS signal unavailable. Reports will be marked Awaiting Location."
              )
            );
          }
        },
        {
          enableHighAccuracy: true,
          timeout: 10000,
          maximumAge: 10000,
        }
      );
    });
  }

  stopWatching() {
    if (this.watchId !== null && navigator.geolocation) {
      navigator.geolocation.clearWatch(this.watchId);
      this.watchId = null;
    }
  }

  getLiveCoordinates() {
    if (this.latitude !== null && this.longitude !== null) {
      return {
        latitude: this.latitude,
        longitude: this.longitude,
        gpsAccuracyM: this.accuracyM,
        locationSource: "gps",
      };
    }
    return {
      latitude: null,
      longitude: null,
      gpsAccuracyM: null,
      locationSource: "none",
    };
  }

  getManualCoordinates() {
    const rawLat = this.manualLatEl.value.trim();
    const rawLng = this.manualLngEl.value.trim();
    if (!rawLat && !rawLng) {
      return this.getLiveCoordinates();
    }
    if (!rawLat || !rawLng) {
      throw new Error("Provide both latitude and longitude, or leave both blank.");
    }
    const lat = Number(rawLat);
    const lng = Number(rawLng);
    if (Number.isNaN(lat) || lat < -90 || lat > 90) {
      throw new Error("Latitude must be between -90 and 90.");
    }
    if (Number.isNaN(lng) || lng < -180 || lng > 180) {
      throw new Error("Longitude must be between -180 and 180.");
    }
    const isGpsMatch = this.latitude === lat && this.longitude === lng;
    return {
      latitude: lat,
      longitude: lng,
      gpsAccuracyM: isGpsMatch ? this.accuracyM : null,
      locationSource: isGpsMatch ? "gps" : "manual",
    };
  }

  _render() {
    const hasCoords = this.latitude !== null && this.longitude !== null;
    const coordText = hasCoords
      ? `${this.latitude.toFixed(5)}, ${this.longitude.toFixed(5)}${this.accuracyM ? ` (±${this.accuracyM}m)` : ""}`
      : `Awaiting Location (${this.stateLabel})`;

    if (this.liveCoordsEl) {
      this.liveCoordsEl.textContent = coordText;
    }
    if (this.manualStatusEl) {
      this.manualStatusEl.textContent = hasCoords ? `GPS ${coordText}` : this.stateLabel;
    }
    if (this.headerBadgeEl) {
      this.headerBadgeEl.textContent = hasCoords
        ? `GPS: ${this.latitude.toFixed(4)}, ${this.longitude.toFixed(4)}`
        : `GPS: ${this.stateLabel}`;
      this.headerBadgeEl.className = `status-pill ${hasCoords ? "status-ok" : ""}`.trim();
    }
  }
}
