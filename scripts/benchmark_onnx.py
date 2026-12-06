"""
Export and benchmark a separate ONNX copy of `models/best_baseline.pt`
without modifying the original PyTorch weights.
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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sample_images() -> list[tuple[str, np.ndarray]]:
    """Build deterministic sample images (including a crop from validation imagery if present)."""
    samples: list[tuple[str, np.ndarray]] = []

    if VAL_COLLAGE_PATH.exists():
        collage = cv2.imread(str(VAL_COLLAGE_PATH))
        if collage is not None:
            h, w = collage.shape[:2]
            # Top-left tile of validation collage contains real asphalt crack texture.
            tile = collage[: h // 4, : w // 4]
            samples.append(("val_tile_1", cv2.resize(tile, (640, 640))))

    # Synthetic asphalt pothole + crack sample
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
        exported = pt_model.export(format="onnx", imgsz=640, simplify=False)
        print(f"Exported ONNX path          : {exported}")

    pt_sha_after = sha256_file(PT_PATH)
    assert pt_sha_before == pt_sha_after, "best_baseline.pt was modified!"
    print(f"Original PT SHA-256 (after) : {pt_sha_after} (UNCHANGED)")

    onnx_model_proto = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model_proto)
    print(f"ONNX size                   : {ONNX_PATH.stat().st_size / (1024 * 1024):.2f} MB")

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    print("ONNX inputs                 :", [(i.name, i.shape, i.type) for i in sess.get_inputs()])
    print("ONNX outputs                :", [(o.name, o.shape, o.type) for o in sess.get_outputs()])

    yolo_onnx = YOLO(str(ONNX_PATH), task="segment")
    samples = load_sample_images()

    print("\n--- Prediction Parity Check (conf=0.25, imgsz=640) ---")
    for name, img in samples:
        pt_res = pt_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
        ox_res = yolo_onnx.predict(img, imgsz=640, conf=0.25, verbose=False)[0]

        pt_dets = [
            (pt_model.names[int(c)], round(float(cf), 3))
            for c, cf in zip(pt_res.boxes.cls.tolist(), pt_res.boxes.conf.tolist())
        ] if pt_res.boxes is not None else []
        ox_dets = [
            (yolo_onnx.names[int(c)], round(float(cf), 3))
            for c, cf in zip(ox_res.boxes.cls.tolist(), ox_res.boxes.conf.tolist())
        ] if ox_res.boxes is not None else []

        pt_masks = len(pt_res.masks.xy) if pt_res.masks is not None else 0
        ox_masks = len(ox_res.masks.xy) if ox_res.masks is not None else 0
        print(f"{name:15s} | PyTorch: {len(pt_dets)} dets ({pt_masks} masks) {pt_dets}")
        print(f"{'':15s} | ONNX   : {len(ox_dets)} dets ({ox_masks} masks) {ox_dets}")

    # Benchmark warmed-up CPU latency over 10 iterations
    bench_img = samples[0][1]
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
