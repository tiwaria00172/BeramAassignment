"""YOLOv8 segmentation inference service for BeRAM Road Damage Detection."""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

from backend.config import (
    CLASS_COLORS_BGR,
    DEFAULT_CLASS_COLOR_BGR,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_LIVE_IMGSZ,
    DEFAULT_PREDICT_IMGSZ,
    MODEL_PATH,
)
from backend.privacy import privacy_protector
from backend.schemas import DetectionOut


@dataclass
class InferenceResult:
    """Internal result holding structured detections and optional encoded image buffers."""

    image_width: int
    image_height: int
    confidence_threshold: float
    inference_time_ms: float
    total_detections: int
    pothole_count: int
    crack_count: int
    detections: list[DetectionOut]
    privacy_applied: bool = False
    faces_blurred: int = 0
    plates_blurred: int = 0
    privacy_note: str | None = None
    original_jpeg_bytes: bytes | None = None
    annotated_jpeg_bytes: bytes | None = None
    annotated_image_base64: str | None = None


class RoadDamageSegmenter:
    """Wraps the pre-trained YOLOv8 segmentation model (`best_baseline.pt`)."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.model: YOLO | None = None
        self.task: str | None = None
        self.classes: dict[int, str] = {}

    def load(self) -> None:
        """Load the existing YOLOv8 weights into memory without modifying the file."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained model weights not found at {self.model_path}")

        self.model = YOLO(str(self.model_path))
        self.task = getattr(self.model, "task", None)
        raw_names = getattr(self.model, "names", {}) or {}
        self.classes = {int(k): str(v) for k, v in raw_names.items()}

        # Warm up both live and full-image input sizes so first requests do not stall.
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        for imgsz in (DEFAULT_LIVE_IMGSZ, DEFAULT_PREDICT_IMGSZ):
            self.model.predict(source=dummy, imgsz=imgsz, conf=DEFAULT_CONF_THRESHOLD, verbose=False)

    @property
    def is_loaded(self) -> bool:
        """Return True when the model instance has been initialized."""
        return self.model is not None

    def decode_image(
        self,
        raw_bytes: bytes,
        encode_original: bool = True,
    ) -> tuple[np.ndarray, bytes | None]:
        """Decode uploaded bytes with EXIF orientation correction into BGR array."""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                oriented = ImageOps.exif_transpose(pil_img).convert("RGB")
                rgb_array = np.array(oriented)
                original_jpeg: bytes | None = None
                if encode_original:
                    jpeg_buffer = io.BytesIO()
                    oriented.save(jpeg_buffer, format="JPEG", quality=92)
                    original_jpeg = jpeg_buffer.getvalue()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Invalid or unsupported image file.") from exc

        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        return bgr_array, original_jpeg

    def predict(
        self,
        raw_bytes: bytes,
        conf: float = DEFAULT_CONF_THRESHOLD,
        iou: float = DEFAULT_IOU_THRESHOLD,
        imgsz: int = DEFAULT_PREDICT_IMGSZ,
        render_annotated: bool = True,
        encode_original: bool = True,
        apply_privacy_blur: bool = False,
    ) -> InferenceResult:
        """Run YOLOv8 segmentation on an image and return detections and optional overlays."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Segmentation model is not loaded.")

        bgr_image, original_jpeg = self.decode_image(
            raw_bytes, encode_original=(encode_original and not apply_privacy_blur)
        )
        height, width = bgr_image.shape[:2]
        total_pixels = float(max(width * height, 1))

        privacy_applied = False
        faces_blurred = 0
        plates_blurred = 0
        privacy_note: str | None = "Privacy blurring disabled for this request."
        if apply_privacy_blur:
            privacy_res = privacy_protector.anonymize(bgr_image)
            bgr_image = privacy_res.image_bgr
            privacy_applied = privacy_res.privacy_applied
            faces_blurred = privacy_res.faces_blurred
            plates_blurred = privacy_res.plates_blurred
            privacy_note = privacy_res.note
            if encode_original:
                ok_orig, enc_orig = cv2.imencode(
                    ".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
                )
                if not ok_orig:
                    raise RuntimeError("Failed to encode anonymized original image.")
                original_jpeg = enc_orig.tobytes()

        start_time = time.perf_counter()
        results = self.model.predict(
            source=bgr_image,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        result = results[0]
        detections = self._extract_detections(result, width, height, total_pixels)

        annotated_bytes: bytes | None = None
        annotated_b64: str | None = None
        if render_annotated:
            annotated_bgr = self._render_segmentation_overlay(bgr_image, detections)
            success, encoded_annotated = cv2.imencode(
                ".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
            )
            if not success:
                raise RuntimeError("Failed to encode annotated segmentation image.")
            annotated_bytes = encoded_annotated.tobytes()
            annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(annotated_bytes).decode("ascii")

        pothole_count = sum(1 for d in detections if d.class_name.lower() == "pothole")
        crack_count = sum(1 for d in detections if d.class_name.lower() == "crack")

        return InferenceResult(
            image_width=width,
            image_height=height,
            confidence_threshold=conf,
            inference_time_ms=round(elapsed_ms, 2),
            total_detections=len(detections),
            pothole_count=pothole_count,
            crack_count=crack_count,
            detections=detections,
            privacy_applied=privacy_applied,
            faces_blurred=faces_blurred,
            plates_blurred=plates_blurred,
            privacy_note=privacy_note,
            original_jpeg_bytes=original_jpeg,
            annotated_jpeg_bytes=annotated_bytes,
            annotated_image_base64=annotated_b64,
        )

    def _extract_detections(
        self,
        result: Any,
        width: int,
        height: int,
        total_pixels: float,
    ) -> list[DetectionOut]:
        """Extract class, confidence, bounding box, and segmentation mask polygons."""
        boxes = getattr(result, "boxes", None)
        masks = getattr(result, "masks", None)
        if boxes is None or len(boxes) == 0:
            return []

        polygons_xy = masks.xy if masks is not None and getattr(masks, "xy", None) is not None else []
        mask_tensors = (
            masks.data.cpu().numpy()
            if masks is not None and getattr(masks, "data", None) is not None
            else None
        )

        detections: list[DetectionOut] = []
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        xyxy_list = boxes.xyxy.cpu().tolist()

        for idx, (cls_val, conf_val, bbox_val) in enumerate(zip(cls_list, conf_list, xyxy_list)):
            class_id = int(cls_val)
            class_name = self.classes.get(class_id, f"class_{class_id}")

            polygon_points: list[list[float]] = []
            if idx < len(polygons_xy) and polygons_xy[idx] is not None:
                raw_poly = polygons_xy[idx]
                polygon_points = [
                    [round(float(pt[0]), 2), round(float(pt[1]), 2)]
                    for pt in raw_poly
                ]

            area_px = 0.0
            if mask_tensors is not None and idx < len(mask_tensors):
                raw_mask = mask_tensors[idx]
                if raw_mask.shape[0] != height or raw_mask.shape[1] != width:
                    resized_mask = cv2.resize(
                        raw_mask.astype(np.float32),
                        (width, height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    area_px = float(np.count_nonzero(resized_mask > 0.5))
                else:
                    area_px = float(np.count_nonzero(raw_mask > 0.5))
            elif len(polygon_points) >= 3:
                contour = np.array(polygon_points, dtype=np.float32)
                area_px = float(cv2.contourArea(contour))

            coverage_pct = min(round((area_px / total_pixels) * 100.0, 2), 100.0)

            detections.append(
                DetectionOut(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=round(float(conf_val), 4),
                    bbox=[round(float(v), 2) for v in bbox_val],
                    mask_polygon=polygon_points,
                    mask_area_px=round(area_px, 1),
                    mask_coverage_pct=coverage_pct,
                )
            )

        return detections

    def _render_segmentation_overlay(
        self,
        bgr_image: np.ndarray,
        detections: list[DetectionOut],
    ) -> np.ndarray:
        """Render semi-transparent segmentation polygons, contours, and labels onto an image copy."""
        annotated = bgr_image.copy()
        if not detections:
            return annotated

        height, width = annotated.shape[:2]
        overlay = annotated.copy()
        line_thickness = max(2, int(round(min(width, height) / 280)))
        font_scale = max(0.5, min(width, height) / 900.0)
        font_thickness = max(1, int(round(font_scale * 2)))

        for det in detections:
            color = CLASS_COLORS_BGR.get(det.class_name.lower(), DEFAULT_CLASS_COLOR_BGR)
            if len(det.mask_polygon) >= 3:
                poly_np = np.array(det.mask_polygon, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(overlay, [poly_np], color)

        annotated = cv2.addWeighted(overlay, 0.38, annotated, 0.62, 0)

        for det in detections:
            color = CLASS_COLORS_BGR.get(det.class_name.lower(), DEFAULT_CLASS_COLOR_BGR)
            if len(det.mask_polygon) >= 3:
                poly_np = np.array(det.mask_polygon, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [poly_np], isClosed=True, color=color, thickness=line_thickness)

            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(1, line_thickness - 1))

            label = f"{det.class_name} {det.confidence * 100:.1f}%"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            pad_x, pad_y = 6, 4
            label_x1 = max(0, min(x1, width - text_w - 2 * pad_x))
            label_y1 = max(text_h + 2 * pad_y, y1)
            box_top = label_y1 - text_h - 2 * pad_y
            box_bottom = label_y1
            box_right = min(width, label_x1 + text_w + 2 * pad_x)

            cv2.rectangle(annotated, (label_x1, box_top), (box_right, box_bottom), color, -1)
            cv2.putText(
                annotated,
                label,
                (label_x1 + pad_x, box_bottom - pad_y - baseline // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA,
            )

        return annotated
