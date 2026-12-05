/**
 * Live WebRTC camera acquisition and file-upload capture helpers.
 */

export class CameraController {
  constructor({ videoEl, canvasEl, previewEl, placeholderEl, statusEl }) {
    this.videoEl = videoEl;
    this.canvasEl = canvasEl;
    this.previewEl = previewEl;
    this.placeholderEl = placeholderEl;
    this.statusEl = statusEl;
    this.stream = null;
  }

  get isStreaming() {
    return Boolean(this.stream);
  }

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error(
        "Camera streaming is unavailable in this browser context. Use Upload / Phone Photo instead."
      );
    }

    this.stop();

    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
    };

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      const reason = err?.name === "NotAllowedError"
        ? "Camera permission was denied."
        : "Unable to access camera device.";
      this.setStatus(reason);
      throw new Error(`${reason} You can still use Upload / Phone Photo.`);
    }

    this.videoEl.srcObject = this.stream;
    await this.videoEl.play();
    this.previewEl.classList.add("hidden");
    this.placeholderEl.classList.add("hidden");
    this.videoEl.classList.remove("hidden");
    this.setStatus("Camera live");
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    this.videoEl.srcObject = null;
    this.videoEl.classList.add("hidden");
    if (this.previewEl.classList.contains("hidden")) {
      this.placeholderEl.classList.remove("hidden");
    }
    this.setStatus("Camera stopped");
  }

  async captureFrameBlob() {
    if (!this.stream || this.videoEl.readyState < 2) {
      throw new Error("Camera stream is not ready yet.");
    }

    const width = this.videoEl.videoWidth || 1280;
    const height = this.videoEl.videoHeight || 720;
    this.canvasEl.width = width;
    this.canvasEl.height = height;

    const ctx = this.canvasEl.getContext("2d");
    ctx.drawImage(this.videoEl, 0, 0, width, height);

    const blob = await new Promise((resolve) =>
      this.canvasEl.toBlob(resolve, "image/jpeg", 0.92)
    );
    if (!blob) {
      throw new Error("Failed to capture frame from camera.");
    }

    const previewUrl = URL.createObjectURL(blob);
    this.showPreviewUrl(previewUrl);
    return { blob, previewUrl };
  }

  showPreviewUrl(url) {
    this.placeholderEl.classList.add("hidden");
    this.videoEl.classList.add("hidden");
    this.previewEl.src = url;
    this.previewEl.classList.remove("hidden");
  }

  setStatus(text) {
    this.statusEl.textContent = text;
  }
}
