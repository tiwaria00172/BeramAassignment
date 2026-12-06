"""
Export and benchmark a separate ONNX copy of `models/best_baseline.pt`
without modifying the original PyTorch weights.
Compares detections, confidence scores, box IoU, mask pixel area, latency, and FPS.
"""

from __future__ import annotations

import hashlib
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
PT_PATH = BASE_DIR / "models" / "best_baseline.pt"
ONNX_PATH = BASE_DIR / "models" / "best_baseline.onnx"
VAL_COLLAGE_PATH = BASE_DIR / "training_outputs" / "val_predictions.jpg"
UPLOADS_DIR = BASE_DIR / "data" / "uploads"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def mask_iou_and_area_diff(pt_mask: np.ndarray, ox_mask: np.ndarray) -> tuple[float, float]:
    """Compute binary mask IoU and pixel area delta between PyTorch and ONNX segmentation masks."""
    pt_bin = pt_mask > 0.5
    ox_bin = ox_mask > 0.5
    inter = float(np.logical_and(pt_bin, ox_bin).sum())
    union = float(np.logical_or(pt_bin, ox_bin).sum())
    iou = 1.0 if union == 0 else inter / union
    area_diff = abs(float(pt_bin.sum()) - float(ox_bin.sum()))
    return iou, area_diff


def load_sample_images() -> list[tuple[str, np.ndarray]]:
    """Load up to 4 real captured road images from data/uploads/ plus synthetic & val samples."""
    samples: list[tuple[str, np.ndarray]] = []

    if UPLOADS_DIR.exists():
        orig_files = sorted(UPLOADS_DIR.glob("*_orig.jpg"))[:4]
        for idx, fp in enumerate(orig_files, start=1):
            img = cv2.imread(str(fp))
            if img is not None:
                samples.append((f"real_road_{idx}", cv2.resize(img, (640, 640))))

    if VAL_COLLAGE_PATH.exists():
        collage = cv2.imread(str(VAL_COLLAGE_PATH))
        if collage is not None:
            h, w = collage.shape[:2]
            samples.append(("val_tile_1", cv2.resize(collage[: h // 4, : w // 4], (640, 640))))

    rng = np.random.default_rng(42)
    synth = rng.integers(80, 105, (640, 640, 3), dtype=np.uint8)
    cv2.ellipse(synth, (320, 300), (90, 60), 0, 0, 360, (30, 30, 32), -1)
    cv2.line(synth, (90, 500), (520, 460), (25, 25, 25), 5)
    samples.append(("synthetic_road", synth))
    return samples


def main() -> None:
    pt_sha_before = sha256_file(PT_PATH)
    print(f"Original PT SHA-256 (before): {pt_sha_before}")
    print(f"Original PT size            : {PT_PATH.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Hardware CPU                : {platform.processor()} ({os.cpu_count()} logical cores)")

    pt_model = YOLO(str(PT_PATH))

    if not ONNX_PATH.exists():
        print("Exporting separate ONNX model at imgsz=640...")
        pt_model.export(format="onnx", imgsz=640, simplify=False)

    pt_sha_after = sha256_file(PT_PATH)
    assert pt_sha_before == pt_sha_after, "best_baseline.pt was modified!"
    print(f"Original PT SHA-256 (after) : {pt_sha_after} (UNCHANGED)")

    onnx.checker.check_model(onnx.load(str(ONNX_PATH)))
    print(f"ONNX size                   : {ONNX_PATH.stat().st_size / (1024 * 1024):.2f} MB")

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    print("ONNX inputs                 :", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
    print("ONNX outputs                :", [(o.name, o.shape, o.type) for o in sess.get_outputs()])

    yolo_onnx = YOLO(str(ONNX_PATH), task="segment")
    samples = load_sample_images()

    print(f"\n--- Prediction Parity Across {len(samples)} Test Images (conf=0.25, imgsz=640) ---")
    for name, img in samples:
        pt_res = pt_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
        ox_res = yolo_onnx.predict(img, imgsz=640, conf=0.25, verbose=False)[0]

        pt_cls = [pt_model.names[int(c)] for c in pt_res.boxes.cls.tolist()] if pt_res.boxes is not None else []
        ox_cls = [yolo_onnx.names[int(c)] for c in ox_res.boxes.cls.tolist()] if ox_res.boxes is not None else []
        pt_conf = [round(float(x), 4) for x in pt_res.boxes.conf.tolist()] if pt_res.boxes is not None else []
        ox_conf = [round(float(x), 4) for x in ox_res.boxes.conf.tolist()] if ox_res.boxes is not None else []
        pt_xyxy = pt_res.boxes.xyxy.tolist() if pt_res.boxes is not None else []
        ox_xyxy = ox_res.boxes.xyxy.tolist() if ox_res.boxes is not None else []
        pt_masks = pt_res.masks.data.cpu().numpy() if pt_res.masks is not None else np.empty((0,))
        ox_masks = ox_res.masks.data.cpu().numpy() if ox_res.masks is not None else np.empty((0,))

        diff_notes = []
        if pt_cls == ox_cls and pt_cls:
            max_conf_diff = max(abs(a - b) for a, b in zip(pt_conf, ox_conf))
            min_iou = min(box_iou(a, b) for a, b in zip(pt_xyxy, ox_xyxy))
            mask_pairs = [
                mask_iou_and_area_diff(pt_masks[i], ox_masks[i])
                for i in range(min(len(pt_masks), len(ox_masks)))
            ]
            min_mask_iou = min(m[0] for m in mask_pairs) if mask_pairs else 0.0
            max_area_diff = max(m[1] for m in mask_pairs) if mask_pairs else 0.0
            diff_notes.append(
                f"max_conf_diff={max_conf_diff:.5f}, min_box_iou={min_iou:.4f}, "
                f"min_mask_iou={min_mask_iou:.4f}, max_mask_area_diff={max_area_diff:.0f}px"
            )
        elif pt_cls != ox_cls:
            diff_notes.append(f"class_diff pt={pt_cls} vs onnx={ox_cls}")
        else:
            diff_notes.append("both 0 detections")

        print(f"{name:15s} | PT={list(zip(pt_cls, pt_conf))} | ONNX={list(zip(ox_cls, ox_conf))} | {'; '.join(diff_notes)}")

    bench_img = samples[-1][1]
    pt_model.predict(bench_img, imgsz=640, conf=0.25, verbose=False)
    yolo_onnx.predict(bench_img, imgsz=640, conf=0.25, verbose=False)

    pt_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        pt_model.predict(bench_img, imgsz=640, conf=0.25, verbose=False)
        pt_times.append((time.perf_counter() - t0) * 1000.0)

    ox_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        yolo_onnx.predict(bench_img, imgsz=640, conf=0.25, verbose=False)
        ox_times.append((time.perf_counter() - t0) * 1000.0)

    pt_avg = sum(pt_times) / len(pt_times)
    ox_avg = sum(ox_times) / len(ox_times)
    print("\n--- 10-Run Warmed CPU Latency Benchmark (imgsz=640) ---")
    print(f"PyTorch avg : {pt_avg:.1f} ms ({1000.0 / pt_avg:.2f} FPS)")
    print(f"ONNX ORT avg: {ox_avg:.1f} ms ({1000.0 / ox_avg:.2f} FPS)")


if __name__ == "__main__":
    main()
