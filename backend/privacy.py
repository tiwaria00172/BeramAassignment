"""
Local privacy protection: YuNet ONNX face detection and YOLOv9-t ONNX number-plate blurring.

Models bundled under `backend/assets/`:
- Face detector : face_detection_yunet_2023mar.onnx (OpenCV Zoo, Apache-2.0, ~0.22 MB)
- Plate detector: yolo-v9-t-384-license-plates-end2end.onnx (open-image-models, MIT, ~7.41 MB)

Fail-safe guarantee: When privacy blurring is enabled and any detector fails to load or run,
`PrivacyProcessingError` is raised so callers reject the request before persisting or exposing
any unblurred image.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from backend.config import BASE_DIR

YUNET_MODEL_PATH = BASE_DIR / "backend" / "assets" / "face_detection_yunet_2023mar.onnx"
PLATE_ONNX_MODEL_PATH = (
    BASE_DIR / "backend" / "assets" / "yolo-v9-t-384-license-plates-end2end.onnx"
)
PLATE_INPUT_SIZE = 384
PLATE_CONF_THRESHOLD = 0.30
FACE_CONF_THRESHOLD = 0.60

PRIVACY_LIMITATION_NOTE = (
    "Local YuNet face and YOLOv9-t ONNX plate blurring applied; missed detections are possible "
    "for occluded, tiny, motion-blurred, or extreme-angle targets."
)


class PrivacyProcessingError(RuntimeError):
    """Raised when enabled privacy anonymization fails, preventing unblurred persistence."""


@dataclass
class PrivacyResult:
    """Outcome of local face and number-plate anonymization."""

    image_bgr: np.ndarray
    privacy_applied: bool
    faces_blurred: int
    plates_blurred: int
    note: str


def _letterbox_384(
    im: np.ndarray,
    new_shape: int = PLATE_INPUT_SIZE,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad BGR image to 384x384 while preserving aspect ratio (YOLOv9 preprocessing)."""
    h, w = im.shape[:2]
    ratio = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * ratio)), int(round(h * ratio)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    resized = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR) if (w, h) != new_unpad else im
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, ratio, (dw, dh)


class PrivacyProtector:
    """Detects and blurs faces (YuNet) and number plates (YOLOv9-t ONNX) locally."""

    def __init__(
        self,
        yunet_path: Path = YUNET_MODEL_PATH,
        plate_onnx_path: Path = PLATE_ONNX_MODEL_PATH,
    ) -> None:
        self.yunet_path = yunet_path
        self.plate_onnx_path = plate_onnx_path
        self._face_detector = None
        self._plate_session: ort.InferenceSession | None = None
        self._plate_input_name: str | None = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        """Return True when both YuNet face detector and YOLOv9-t plate session are initialized."""
        return self._face_detector is not None and self._plate_session is not None

    def warmup(self) -> None:
        """Initialize both privacy models at startup so readiness can be verified immediately."""
        with self._lock:
            self._get_face_detector(320, 320)
            self._get_plate_session()

    def _get_face_detector(self, width: int, height: int):
        """Lazily initialize OpenCV YuNet face detector and update input dimensions."""
        if not self.yunet_path.exists():
            raise PrivacyProcessingError(f"Face detector weights missing: {self.yunet_path.name}")
        if not hasattr(cv2, "FaceDetectorYN"):
            raise PrivacyProcessingError("OpenCV FaceDetectorYN is unavailable in this build.")
        if self._face_detector is None:
            self._face_detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                (width, height),
                score_threshold=FACE_CONF_THRESHOLD,
                nms_threshold=0.3,
                top_k=500,
            )
            if self._face_detector is None:
                raise PrivacyProcessingError("Failed to initialize YuNet face detector.")
        else:
            self._face_detector.setInputSize((width, height))
        return self._face_detector

    def _get_plate_session(self) -> tuple[ort.InferenceSession, str]:
        """Lazily initialize ONNX Runtime session for YOLOv9-t license plate detection."""
        if not self.plate_onnx_path.exists():
            raise PrivacyProcessingError(
                f"Number-plate detector weights missing: {self.plate_onnx_path.name}"
            )
        if self._plate_session is None or self._plate_input_name is None:
            self._plate_session = ort.InferenceSession(
                str(self.plate_onnx_path),
                providers=["CPUExecutionProvider"],
            )
            self._plate_input_name = self._plate_session.get_inputs()[0].name
        return self._plate_session, self._plate_input_name

    def _detect_faces(self, bgr_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Return list of (x, y, w, h) bounding boxes for detected human faces."""
        height, width = bgr_image.shape[:2]
        if width < 20 or height < 20:
            return []

        with self._lock:
            detector = self._get_face_detector(width, height)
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
        """Run YOLOv9-t ONNX license plate detection and return (x, y, w, h) boxes."""
        height, width = bgr_image.shape[:2]
        if width < 20 or height < 20:
            return []

        padded, ratio, (dw, dh) = _letterbox_384(bgr_image, PLATE_INPUT_SIZE)
        tensor = padded.transpose((2, 0, 1))[::-1] / 255.0
        tensor = np.expand_dims(tensor.astype(np.float32), axis=0)

        with self._lock:
            session, input_name = self._get_plate_session()
            preds = session.run(None, {input_name: tensor})[0]

        if preds is None or len(preds) == 0:
            return []

        boxes: list[tuple[int, int, int, int]] = []
        for row in preds:
            if len(row) < 7:
                continue
            score = float(row[6])
            if score < PLATE_CONF_THRESHOLD:
                continue
            x1 = max(0, int(round((float(row[1]) - dw) / ratio)))
            y1 = max(0, int(round((float(row[2]) - dh) / ratio)))
            x2 = min(width, int(round((float(row[3]) - dw) / ratio)))
            y2 = min(height, int(round((float(row[4]) - dh) / ratio)))
            w = x2 - x1
            h = y2 - y1
            if w > 4 and h > 4:
                boxes.append((x1, y1, w, h))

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

        Raises `PrivacyProcessingError` if enabled anonymization fails so callers never
        persist or expose an unprocessed image.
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
        try:
            faces_blurred = 0
            plates_blurred = 0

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
        except PrivacyProcessingError:
            raise
        except Exception as exc:
            raise PrivacyProcessingError(
                "Privacy protection processing failed; image rejected before storage."
            ) from exc


privacy_protector = PrivacyProtector()
