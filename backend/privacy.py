"""Local privacy protection: face (YuNet ONNX) and number-plate blurring before storage."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backend.config import BASE_DIR

YUNET_MODEL_PATH = BASE_DIR / "backend" / "assets" / "face_detection_yunet_2023mar.onnx"
PRIVACY_LIMITATION_NOTE = (
    "Local automated face and plate blurring applied; missed detections are possible for "
    "occluded, small, or extreme-angle targets."
)


@dataclass
class PrivacyResult:
    """Outcome of local face and number-plate anonymization."""

    image_bgr: np.ndarray
    privacy_applied: bool
    faces_blurred: int
    plates_blurred: int
    note: str


class PrivacyProtector:
    """Detects and blurs faces and vehicle registration plates locally without external APIs."""

    def __init__(self, yunet_path: Path = YUNET_MODEL_PATH) -> None:
        self.yunet_path = yunet_path
        self._face_detector = None
        self._lock = threading.Lock()

    def _get_face_detector(self, width: int, height: int):
        """Lazily initialize OpenCV YuNet face detector and update input dimensions."""
        if not self.yunet_path.exists() or not hasattr(cv2, "FaceDetectorYN"):
            return None
        if self._face_detector is None:
            self._face_detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (width, height),
                score_threshold=0.6,
                nms_threshold=0.3,
                top_k=500,
            )
        else:
            self._face_detector.setInputSize((width, height))
        return self._face_detector

    def _detect_faces(self, bgr_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return list of (x, y, w, h) bounding boxes for detected human faces."""
        height, width = bgr_image.shape[:2]
        if width < 20 or height < 20:
            return []

        with self._lock:
            detector = self._get_face_detector(width, height)
            if detector is None:
                return []
            _, faces = detector.detect(bgr_image)

        if faces is None or len(faces) == 0:
            return []

        boxes: list[tuple[int, int, int, int]] = []
        for row in faces:
            x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            if w > 4 and h > 4:
                boxes.append((x, y, w, h))
        return boxes

    def _detect_plates(self, bgr_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        Detect candidate rectangular vehicle license-plate regions using local OpenCV morphology.

        Combines top-hat/black-hat contrast, vertical Sobel character-edge gradients,
        horizontal morphological closing, aspect-ratio filtering (1.8..5.8), and edge density.
        """
        height, width = bgr_image.shape[:2]
        if width < 60 or height < 40:
            return []

        img_area = float(width * height)
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 9, 55, 55)

        # Highlight character strokes on light or dark plates via Sobel horizontal derivatives.
        grad_x = cv2.Sobel(filtered, cv2.CV_32F, 1, 0, ksize=3)
        abs_grad_x = cv2.convertScaleAbs(grad_x)

        kx = max(13, int(round(width * 0.028)) | 1)
        ky = max(5, int(round(height * 0.012)) | 1)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        closed = cv2.morphologyEx(abs_grad_x, cv2.MORPH_CLOSE, close_kernel)
        closed = cv2.dilate(closed, None, iterations=1)

        _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h <= 8 or w <= 24:
                continue
            aspect = w / float(h)
            rect_area = float(w * h)
            area_ratio = rect_area / img_area
            if not (1.8 <= aspect <= 5.8):
                continue
            if not (0.0008 <= area_ratio <= 0.08):
                continue

            contour_area = float(cv2.contourArea(cnt))
            extent = contour_area / max(rect_area, 1.0)
            if extent < 0.25:
                continue

            roi = gray[y : y + h, x : x + w]
            roi_edges = abs_grad_x[y : y + h, x : x + w]
            # Require crisp character-like contrast and edge density inside the candidate plate.
            if float(np.std(roi)) < 28.0 or float(np.mean(roi_edges)) < 22.0:
                continue

            boxes.append((x, y, w, h))

        return boxes

    @staticmethod
    def _blur_region(image: np.ndarray, box: tuple[int, int, int, int]) -> None:
        """Apply pixelation + Gaussian blur inside an expanded bounding box in place."""
        height, width = image.shape[:2]
        x, y, w, h = box
        pad_x = max(2, int(round(w * 0.1)))
        pad_y = max(2, int(round(h * 0.1)))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return

        roi = image[y1:y2, x1:x2]
        rh, rw = roi.shape[:2]
        # Pixelate down and back up, then smooth with Gaussian blur so text/features are unreadable.
        small_w = max(4, rw // 10)
        small_h = max(4, rh // 10)
        pixelated = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(pixelated, (rw, rh), interpolation=cv2.INTER_NEAREST)

        ksize = max(15, (min(rw, rh) // 2) | 1)
        blurred = cv2.GaussianBlur(pixelated, (ksize, ksize), 0)
        image[y1:y2, x1:x2] = blurred

    def anonymize(
        self,
        bgr_image: np.ndarray,
        enable_face_blur: bool = True,
        enable_plate_blur: bool = True,
    ) -> PrivacyResult:
        """
        Detect and blur faces and license plates on a copy of `bgr_image`.

        Preserves exact image dimensions and never fails the parent inference pipeline.
        """
        if not enable_face_blur and not enable_plate_blur:
            return PrivacyResult(
                image_bgr=bgr_image,
                privacy_applied=False,
                faces_blurred=0,
                plates_blurred=0,
                note="Privacy blurring disabled by request/configuration.",
            )

        output = bgr_image.copy()
        faces_blurred = 0
        plates_blurred = 0

        try:
            if enable_face_blur:
                face_boxes = self._detect_faces(output)
                for box in face_boxes:
                    self._blur_region(output, box)
                faces_blurred = len(face_boxes)

            if enable_plate_blur:
                plate_boxes = self._detect_plates(output)
                for box in plate_boxes:
                    self._blur_region(output, box)
                plates_blurred = len(plate_boxes)

            return PrivacyResult(
                image_bgr=output,
                privacy_applied=True,
                faces_blurred=faces_blurred,
                plates_blurred=plates_blurred,
                note=PRIVACY_LIMITATION_NOTE,
            )
        except Exception:
            return PrivacyResult(
                image_bgr=bgr_image,
                privacy_applied=False,
                faces_blurred=0,
                plates_blurred=0,
                note="Privacy processor encountered an error; image left unblurred.",
            )


privacy_protector = PrivacyProtector()
