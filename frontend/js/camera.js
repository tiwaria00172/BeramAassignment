/**
 * Live WebRTC camera acquisition, real-time segmentation mask overlay, and file-upload capture.
 */

const CLASS_COLORS = {
  pothole: { fill: "rgba(239, 68, 68, 0.36)", stroke: "#ef4444" },
  crack: { fill: "rgba(245, 158, 11, 0.36)", stroke: "#f59e0b" },
};

export class CameraController {
  constructor({ videoEl, canvasEl, overlayCanvasEl, hudEl, previewEl, placeholderEl, statusEl }) {
    this.videoEl = videoEl;
    this.canvasEl = canvasEl;
    this.overlayCanvasEl = overlayCanvasEl;
    this.hudEl = hudEl;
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
    this.overlayCanvasEl.classList.remove("hidden");
    this.hudEl.classList.remove("hidden");
    this.clearOverlay();
    this.setStatus("Camera live");
  }

  stop() {
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    this.videoEl.srcObject = null;
    this.videoEl.classList.add("hidden");
    this.overlayCanvasEl.classList.add("hidden");
    this.hudEl.classList.add("hidden");
    this.clearOverlay();
    if (this.previewEl.classList.contains("hidden")) {
      this.placeholderEl.classList.remove("hidden");
    }
    this.setStatus("Camera stopped");
  }

  async captureFrameBlob({ maxDimension = 1280, quality = 0.9, updatePreview = true } = {}) {
    if (!this.stream || this.videoEl.readyState < 2) {
      throw new Error("Camera stream is not ready yet.");
    }

    const srcWidth = this.videoEl.videoWidth || 640;
    const srcHeight = this.videoEl.videoHeight || 480;
    const scale = Math.min(1, maxDimension / Math.max(srcWidth, srcHeight));
    const width = Math.max(1, Math.round(srcWidth * scale));
    const height = Math.max(1, Math.round(srcHeight * scale));

    this.canvasEl.width = width;
    this.canvasEl.height = height;

    const ctx = this.canvasEl.getContext("2d");
    ctx.drawImage(this.videoEl, 0, 0, width, height);

    const blob = await new Promise((resolve) =>
      this.canvasEl.toBlob(resolve, "image/jpeg", quality)
    );
    if (!blob) {
      throw new Error("Failed to capture frame from camera.");
    }

    let previewUrl = null;
    if (updatePreview) {
      previewUrl = URL.createObjectURL(blob);
      this.showPreviewUrl(previewUrl);
    }
    return { blob, previewUrl, width, height };
  }

  /**
   * Align overlay canvas to the rendered object-fit: contain video area and draw live polygons.
   */
  drawLiveSegmentation(detections, frameWidth, frameHeight) {
    const canvas = this.overlayCanvasEl;
    const video = this.videoEl;
    if (!video || !video.clientWidth || !video.clientHeight || !frameWidth || !frameHeight) {
      return;
    }

    const boxW = video.clientWidth;
    const boxH = video.clientHeight;
    const videoAspect = frameWidth / frameHeight;
    const boxAspect = boxW / boxH;

    let drawW = boxW;
    let drawH = boxH;
    if (videoAspect > boxAspect) {
      drawH = boxW / videoAspect;
    } else {
      drawW = boxH * videoAspect;
    }

    const offsetLeft = video.offsetLeft + (boxW - drawW) / 2;
    const offsetTop = video.offsetTop + (boxH - drawH) / 2;

    canvas.style.left = `${offsetLeft}px`;
    canvas.style.top = `${offsetTop}px`;
    canvas.style.width = `${drawW}px`;
    canvas.style.height = `${drawH}px`;
    canvas.width = frameWidth;
    canvas.height = frameHeight;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, frameWidth, frameHeight);

    const lineWidth = Math.max(2, Math.round(Math.min(frameWidth, frameHeight) / 240));
    const fontSize = Math.max(13, Math.round(Math.min(frameWidth, frameHeight) / 34));
    ctx.font = `600 ${fontSize}px system-ui, sans-serif`;

    detections.forEach((det) => {
      const palette = CLASS_COLORS[det.class_name?.toLowerCase()] || {
        fill: "rgba(59, 130, 246, 0.36)",
        stroke: "#3b82f6",
      };

      if (det.mask_polygon && det.mask_polygon.length >= 3) {
        ctx.beginPath();
        det.mask_polygon.forEach(([x, y], idx) => {
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.fillStyle = palette.fill;
        ctx.fill();
        ctx.lineWidth = lineWidth;
        ctx.strokeStyle = palette.stroke;
        ctx.stroke();
      } else if (det.bbox && det.bbox.length === 4) {
        const [x1, y1, x2, y2] = det.bbox;
        ctx.lineWidth = lineWidth;
        ctx.strokeStyle = palette.stroke;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }

      if (det.bbox && det.bbox.length === 4) {
        const [x1, y1] = det.bbox;
        const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;
        const textW = ctx.measureText(label).width;
        const padX = 6;
        const boxHLabel = fontSize + 8;
        const lx = Math.max(0, Math.min(x1, frameWidth - textW - padX * 2));
        const ly = Math.max(boxHLabel, y1);

        ctx.fillStyle = palette.stroke;
        ctx.fillRect(lx, ly - boxHLabel, textW + padX * 2, boxHLabel);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, lx + padX, ly - 5);
      }
    });
  }

  clearOverlay() {
    const ctx = this.overlayCanvasEl.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, this.overlayCanvasEl.width, this.overlayCanvasEl.height);
    }
  }

  setHudText(text) {
    this.hudEl.textContent = text;
  }

  showPreviewUrl(url) {
    this.placeholderEl.classList.add("hidden");
    this.videoEl.classList.add("hidden");
    this.overlayCanvasEl.classList.add("hidden");
    this.hudEl.classList.add("hidden");
    this.previewEl.src = url;
    this.previewEl.classList.remove("hidden");
  }

  setStatus(text) {
    this.statusEl.textContent = text;
  }
}
