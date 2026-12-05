/**
 * Browser Geolocation API integration with manual coordinate fallback.
 */

export class GeoController {
  constructor({ statusEl, accuracyEl, latInput, lngInput }) {
    this.statusEl = statusEl;
    this.accuracyEl = accuracyEl;
    this.latInput = latInput;
    this.lngInput = lngInput;
    this.source = "none";

    const markManual = () => {
      const hasBoth = this.latInput.value.trim() !== "" && this.lngInput.value.trim() !== "";
      this.source = hasBoth ? "manual" : "none";
      this.statusEl.textContent = hasBoth ? "Manual coordinates" : "Location not captured";
    };

    this.latInput.addEventListener("input", markManual);
    this.lngInput.addEventListener("input", markManual);
  }

  requestLocation() {
    return new Promise((resolve, reject) => {
      if (!navigator.geolocation) {
        this.statusEl.textContent = "Geolocation unsupported";
        this.accuracyEl.textContent = "Enter latitude and longitude manually if needed.";
        reject(new Error("Browser Geolocation API is not supported."));
        return;
      }

      this.statusEl.textContent = "Requesting GPS...";
      this.accuracyEl.textContent = "Waiting for location permission...";

      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const lat = Number(pos.coords.latitude.toFixed(6));
          const lng = Number(pos.coords.longitude.toFixed(6));
          const acc = Math.round(pos.coords.accuracy || 0);

          this.latInput.value = String(lat);
          this.lngInput.value = String(lng);
          this.source = "gps";
          this.statusEl.textContent = "GPS locked";
          this.accuracyEl.textContent = `Accuracy: ±${acc} m`;
          resolve({ latitude: lat, longitude: lng, accuracy: acc });
        },
        (err) => {
          const msg = err.code === 1
            ? "Location permission denied. Enter coordinates manually or submit without GPS."
            : "Could not obtain GPS fix. Enter coordinates manually if available.";
          this.statusEl.textContent = "GPS unavailable";
          this.accuracyEl.textContent = msg;
          reject(new Error(msg));
        },
        {
          enableHighAccuracy: true,
          timeout: 12000,
          maximumAge: 15000,
        }
      );
    });
  }

  getCoordinates() {
    const rawLat = this.latInput.value.trim();
    const rawLng = this.lngInput.value.trim();

    if (!rawLat && !rawLng) {
      return { latitude: null, longitude: null, locationSource: "none" };
    }
    if (!rawLat || !rawLng) {
      throw new Error("Please provide both latitude and longitude, or leave both blank.");
    }

    const latitude = Number(rawLat);
    const longitude = Number(rawLng);
    if (Number.isNaN(latitude) || latitude < -90 || latitude > 90) {
      throw new Error("Latitude must be between -90 and 90.");
    }
    if (Number.isNaN(longitude) || longitude < -180 || longitude > 180) {
      throw new Error("Longitude must be between -180 and 180.");
    }

    return {
      latitude,
      longitude,
      locationSource: this.source === "gps" ? "gps" : "manual",
    };
  }
}
