"""Automated API, tracking, duplicate-prevention, and segmentation tests for BeRAM v2."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend import main as app_main
from backend.config import MODEL_PATH
from backend.database import Base, get_db
from backend.inference import InferenceResult, RoadDamageSegmenter
from backend.schemas import DetectionOut


def _make_road_test_image(width: int = 640, height: int = 480) -> bytes:
    """Create a synthetic asphalt-like JPEG image in memory for endpoint testing."""
    rng = np.random.default_rng(42)
    noise = rng.integers(75, 105, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(noise, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse((200, 180, 340, 290), fill=(32, 32, 34), outline=(55, 55, 58), width=4)
    draw.line([(80, 380), (190, 350), (310, 365), (470, 330)], fill=(25, 25, 25), width=5)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated FastAPI TestClient with a temporary SQLite DB and uploads folder."""
    test_db_path = tmp_path / "test_beram_v2.db"
    test_uploads_dir = tmp_path / "uploads"
    test_uploads_dir.mkdir(parents=True, exist_ok=True)

    test_engine = create_engine(
        f"sqlite:///{test_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(test_engine, "connect")
    def _fk_on(dbapi_conn, _record) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(app_main, "UPLOADS_DIR", test_uploads_dir)
    monkeypatch.setattr("backend.repository.UPLOADS_DIR", test_uploads_dir, raising=False)
    monkeypatch.setattr(app_main, "init_db", lambda: Base.metadata.create_all(bind=test_engine))
    app_main.app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app_main.app) as test_client:
        yield test_client, test_uploads_dir

    app_main.app.dependency_overrides.clear()
    test_engine.dispose()


def test_existing_model_weights_untouched():
    assert MODEL_PATH.exists()
    assert MODEL_PATH.stat().st_size == 23841716


def test_health_model_info_and_frontend(client):
    test_client, _ = client
    res = test_client.get("/api/health")
    assert res.status_code == 200
    payload = res.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_task"] == "segment"
    assert payload["classes"] == {"0": "pothole", "1": "crack"}
    assert payload["database_ok"] is True
    assert payload["privacy_detectors_loaded"] is True

    info_res = test_client.get("/api/model-info")
    assert info_res.status_code == 200
    info = info_res.json()
    assert info["baseline_metrics"]["pothole_mask_map50"] == pytest.approx(0.9350)
    assert info["baseline_metrics"]["crack_mask_map50"] == pytest.approx(0.4550)

    root_res = test_client.get("/")
    assert root_res.status_code == 200


def test_predict_and_live_detect_endpoints(client):
    test_client, _ = client
    img_bytes = _make_road_test_image()

    res = test_client.post(
        "/api/predict?conf=0.25",
        files={"file": ("road.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["annotated_image_base64"].startswith("data:image/jpeg;base64,")
    assert data["image_width"] == 640
    assert data["image_height"] == 480

    # Fast live detect omits annotated_image_base64 by default
    live_res = test_client.post(
        "/api/live/detect?conf=0.25",
        files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
    )
    assert live_res.status_code == 200
    live_data = live_res.json()
    assert live_data["annotated_image_base64"] is None
    assert isinstance(live_data["detections"], list)

    bad_res = test_client.post(
        "/api/predict",
        files={"file": ("bad.txt", b"not an image", "text/plain")},
    )
    assert bad_res.status_code == 400


def test_manual_report_admin_patch_and_analytics(client):
    test_client, uploads_dir = client
    img_bytes = _make_road_test_image()

    # Submit manual report WITHOUT GPS -> should mark location_status = awaiting_location
    create_res = test_client.post(
        "/api/reports",
        files={"file": ("road.jpg", img_bytes, "image/jpeg")},
        data={"notes": "Indoor upload test", "conf": "0.25"},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    rid = created["id"]
    assert created["source"] == "manual_upload"
    assert created["status"] == "Pending Review"
    assert created["location_status"] == "awaiting_location"
    assert created["latitude"] is None

    # Admin updates status + attaches coordinates
    patch_res = test_client.patch(
        f"/api/reports/{rid}",
        json={"status": "Verified", "latitude": 12.9716, "longitude": 77.5946},
    )
    assert patch_res.status_code == 200
    patched = patch_res.json()
    assert patched["status"] == "Verified"
    assert patched["location_status"] == "captured"
    assert patched["latitude"] == pytest.approx(12.9716)

    # Filter & search
    list_res = test_client.get("/api/reports?status=Verified&q=Indoor")
    assert list_res.status_code == 200
    assert list_res.json()["count"] == 1

    # Analytics summary & distribution
    summary = test_client.get("/api/analytics/summary").json()
    assert summary["total_reports"] == 1
    assert summary["verified_count"] == 1
    assert summary["awaiting_location_count"] == 0

    dist = test_client.get("/api/analytics/damage-distribution").json()
    assert any(item["label"] == "Verified" and item["count"] == 1 for item in dist["by_status"])

    # Delete and verify file cleanup
    orig_file = uploads_dir / created["original_image_url"].split("/media/")[-1]
    seg_file = uploads_dir / created["annotated_image_url"].split("/media/")[-1]
    assert orig_file.exists() and seg_file.exists()

    del_res = test_client.delete(f"/api/reports/{rid}")
    assert del_res.status_code == 204
    assert not orig_file.exists() and not seg_file.exists()


def test_live_register_duplicate_prevention(client, monkeypatch: pytest.MonkeyPatch):
    """
    Verify multi-factor duplicate prevention:
    1. Repeated frames of the same tracked pothole -> 1 report, observation_count incremented.
    2. A second distinct visual track at the same GPS -> separate report (not GPS-only).
    """
    test_client, _ = client
    img_bytes = _make_road_test_image()

    def _fake_predict(*_args, **_kwargs) -> InferenceResult:
        det = DetectionOut(
            class_id=0,
            class_name="pothole",
            confidence=0.91,
            bbox=[100.0, 120.0, 260.0, 240.0],
            mask_polygon=[[100.0, 120.0], [260.0, 120.0], [260.0, 240.0], [100.0, 240.0]],
            mask_area_px=19200.0,
            mask_coverage_pct=6.25,
        )
        return InferenceResult(
            image_width=640,
            image_height=480,
            confidence_threshold=0.25,
            inference_time_ms=120.0,
            total_detections=1,
            pothole_count=1,
            crack_count=0,
            detections=[det],
            original_jpeg_bytes=img_bytes,
            annotated_jpeg_bytes=img_bytes,
            annotated_image_base64="data:image/jpeg;base64,AA==",
        )

    monkeypatch.setattr(app_main.segmenter, "predict", _fake_predict)

    # Frame 1 of track sessA:t1 -> creates Report #1
    r1 = test_client.post(
        "/api/live/register",
        files={"file": ("f1.jpg", img_bytes, "image/jpeg")},
        data={
            "latitude": "12.9716",
            "longitude": "77.5946",
            "gps_accuracy_m": "4.5",
            "location_source": "gps",
            "track_key": "sessA:t1",
            "damage_type": "pothole",
        },
    )
    assert r1.status_code == 201
    p1 = r1.json()
    assert p1["action"] == "created"
    assert p1["duplicate_prevented"] is False
    assert p1["report"]["observation_count"] == 1

    # Frame 2 of SAME track sessA:t1 -> updates existing Report #1 (observation_count = 2)
    r2 = test_client.post(
        "/api/live/register",
        files={"file": ("f2.jpg", img_bytes, "image/jpeg")},
        data={
            "latitude": "12.97162",
            "longitude": "77.59462",
            "gps_accuracy_m": "5.0",
            "location_source": "gps",
            "track_key": "sessA:t1",
            "damage_type": "pothole",
        },
    )
    assert r2.status_code == 201
    p2 = r2.json()
    assert p2["action"] == "updated_existing"
    assert p2["duplicate_prevented"] is True
    assert p2["report"]["id"] == p1["report"]["id"]
    assert p2["report"]["observation_count"] == 2

    # Distinct visual track sessA:t2 at same GPS -> creates a NEW Report #2
    r3 = test_client.post(
        "/api/live/register",
        files={"file": ("f3.jpg", img_bytes, "image/jpeg")},
        data={
            "latitude": "12.9716",
            "longitude": "77.5946",
            "gps_accuracy_m": "4.5",
            "location_source": "gps",
            "track_key": "sessA:t2",
            "damage_type": "pothole",
        },
    )
    assert r3.status_code == 201
    p3 = r3.json()
    assert p3["action"] == "created"
    assert p3["report"]["id"] != p1["report"]["id"]


def test_segmentation_mask_extraction_and_overlay():
    """Verify polygon mask extraction, area/coverage math, and OpenCV overlay rendering."""
    seg = RoadDamageSegmenter(model_path=MODEL_PATH)
    seg.classes = {0: "pothole", 1: "crack"}

    mask_tensor = torch.zeros((1, 480, 640), dtype=torch.float32)
    mask_tensor[0, 100:200, 150:300] = 1.0

    class _FakeBoxes:
        def __init__(self):
            self.cls = torch.tensor([0.0])
            self.conf = torch.tensor([0.875])
            self.xyxy = torch.tensor([[150.0, 100.0, 300.0, 200.0]])

        def __len__(self) -> int:
            return len(self.cls)

    fake_result = SimpleNamespace(
        boxes=_FakeBoxes(),
        masks=SimpleNamespace(
            xy=[np.array([[150.0, 100.0], [300.0, 100.0], [300.0, 200.0], [150.0, 200.0]])],
            data=mask_tensor,
        ),
    )

    detections = seg._extract_detections(fake_result, width=640, height=480, total_pixels=float(640 * 480))
    assert len(detections) == 1
    det = detections[0]
    assert det.class_name == "pothole"
    assert det.confidence == pytest.approx(0.875)
    assert len(det.mask_polygon) == 4
    assert det.mask_area_px == pytest.approx(15000.0)
    assert det.mask_coverage_pct == pytest.approx(round((15000.0 / (640 * 480)) * 100, 2))

    canvas = np.full((480, 640, 3), 90, dtype=np.uint8)
    rendered = seg._render_segmentation_overlay(canvas, detections)
    assert rendered.shape == (480, 640, 3)
    assert not np.array_equal(rendered, canvas)


def test_road_health_map_clustering_and_filters(client, monkeypatch: pytest.MonkeyPatch):
    """Verify Road Health Map density clustering, severity estimation, filters, and missing GPS."""
    test_client, _ = client
    img_bytes = _make_road_test_image()

    def _pothole_predict(*_args, **_kwargs) -> InferenceResult:
        det = DetectionOut(
            class_id=0,
            class_name="pothole",
            confidence=0.92,
            bbox=[100.0, 100.0, 300.0, 300.0],
            mask_polygon=[[100.0, 100.0], [300.0, 100.0], [300.0, 300.0], [100.0, 300.0]],
            mask_area_px=40000.0,
            mask_coverage_pct=13.0,
        )
        return InferenceResult(
            image_width=640,
            image_height=480,
            confidence_threshold=0.25,
            inference_time_ms=110.0,
            total_detections=1,
            pothole_count=1,
            crack_count=0,
            detections=[det],
            privacy_applied=True,
            original_jpeg_bytes=img_bytes,
            annotated_jpeg_bytes=img_bytes,
            annotated_image_base64="data:image/jpeg;base64,AA==",
        )

    monkeypatch.setattr(app_main.segmenter, "predict", _pothole_predict)

    # Create 3 nearby geotagged pothole reports + 1 report without GPS
    for i in range(3):
        r = test_client.post(
            "/api/reports",
            files={"file": (f"p{i}.jpg", img_bytes, "image/jpeg")},
            data={"latitude": f"12.9716{i}", "longitude": "77.59460", "location_source": "gps"},
        )
        assert r.status_code == 201
        created_rep = r.json()
        assert created_rep["severity_is_estimated"] is True
        assert created_rep["estimated_severity_level"] in {"High", "Critical"}
        assert created_rep["severity_coverage_pct"] == pytest.approx(13.0)
        assert "Estimated (not ground truth)" in (created_rep["severity_basis"] or "")

    r_no_gps = test_client.post(
        "/api/reports",
        files={"file": ("nogps.jpg", img_bytes, "image/jpeg")},
        data={"notes": "No GPS"},
    )
    assert r_no_gps.status_code == 201

    map_res = test_client.get("/api/map/road-health?damage_type=pothole")
    assert map_res.status_code == 200
    payload = map_res.json()
    assert payload["total_reports"] == 4
    assert payload["geotagged_reports"] == 3
    assert payload["awaiting_location_count"] == 1
    assert len(payload["clusters"]) == 1
    assert payload["clusters"][0]["health_color"] in {"orange", "red"}
    assert payload["clusters"][0]["report_count"] == 3

    crack_map = test_client.get("/api/map/road-health?damage_type=crack").json()
    assert crack_map["geotagged_reports"] == 0
    assert crack_map["clusters"] == []


def test_privacy_blur_plates_faces_and_storage(client):
    """Verify local plate/face anonymization preserves dimensions and blurs stored media."""
    import cv2
    from backend.privacy import privacy_protector

    test_client, uploads_dir = client

    # Create vehicle rear image with clear registration plate
    img = np.full((480, 640, 3), 70, dtype=np.uint8)
    cv2.rectangle(img, (210, 260), (410, 315), (242, 242, 242), -1)
    cv2.rectangle(img, (210, 260), (410, 315), (25, 25, 25), 2)
    cv2.putText(img, "KA01AB1234", (222, 298), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 3)

    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    plate_bytes = enc.tobytes()

    res = test_client.post(
        "/api/reports",
        files={"file": ("plate_road.jpg", plate_bytes, "image/jpeg")},
        data={"privacy_blur": "true", "conf": "0.25"},
    )
    assert res.status_code == 201
    created = res.json()
    assert created["privacy_applied"] is True
    assert created["plates_blurred"] >= 1
    assert created["image_width"] == 640
    assert created["image_height"] == 480

    # Verify stored original and segmented images on disk have blurred plate pixels
    orig_path = uploads_dir / created["original_image_url"].split("/media/")[-1]
    seg_path = uploads_dir / created["annotated_image_url"].split("/media/")[-1]
    saved_orig = cv2.imread(str(orig_path))
    saved_seg = cv2.imread(str(seg_path))
    assert saved_orig.shape == (480, 640, 3)
    assert saved_seg.shape == (480, 640, 3)
    assert not np.array_equal(saved_orig[265:310, 220:400], img[265:310, 220:400])

    # Empty/no-face/no-plate image should not crash
    clean_road = np.full((320, 320, 3), 90, dtype=np.uint8)
    clean_res = privacy_protector.anonymize(clean_road)
    assert clean_res.image_bgr.shape == (320, 320, 3)
    assert clean_res.privacy_applied is True
    assert clean_res.faces_blurred == 0
    assert clean_res.plates_blurred == 0


def test_privacy_face_blur_and_failsafe_rejection(client, monkeypatch: pytest.MonkeyPatch):
    """Verify face blurring and strict fail-safe: failures never save or expose unblurred images."""
    import cv2
    from backend.privacy import PrivacyProcessingError, privacy_protector

    test_client, uploads_dir = client
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    # High-contrast region representing a detected face bbox
    cv2.rectangle(img, (180, 90), (280, 210), (220, 190, 170), -1)
    cv2.circle(img, (210, 135), 8, (20, 20, 20), -1)
    cv2.circle(img, (250, 135), 8, (20, 20, 20), -1)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    img_bytes = enc.tobytes()

    # 1. Simulate detected face box returned by YuNet detector -> must blur & record faces_blurred=1
    monkeypatch.setattr(privacy_protector, "_detect_faces", lambda _bgr: [(180, 90, 100, 120)])
    monkeypatch.setattr(privacy_protector, "_detect_plates", lambda _bgr: [])

    res = test_client.post(
        "/api/reports",
        files={"file": ("face_road.jpg", img_bytes, "image/jpeg")},
        data={"privacy_blur": "true", "conf": "0.25"},
    )
    assert res.status_code == 201
    created = res.json()
    assert created["privacy_applied"] is True
    assert created["faces_blurred"] == 1
    assert created["plates_blurred"] == 0
    orig_path = uploads_dir / created["original_image_url"].split("/media/")[-1]
    saved_orig = cv2.imread(str(orig_path))
    assert not np.array_equal(saved_orig[100:200, 190:270], img[100:200, 190:270])

    # Clear created report before fail-safe test
    assert test_client.delete(f"/api/reports/{created['id']}").status_code == 204
    assert len(list(uploads_dir.iterdir())) == 0

    # 2. Simulate detector failure -> upload MUST be rejected (503) and NO files saved
    def _fail_detect(_bgr):
        raise PrivacyProcessingError("Simulated YuNet failure")

    monkeypatch.setattr(privacy_protector, "_detect_faces", _fail_detect)

    fail_report = test_client.post(
        "/api/reports",
        files={"file": ("face_road.jpg", img_bytes, "image/jpeg")},
        data={"privacy_blur": "true", "conf": "0.25"},
    )
    assert fail_report.status_code == 503
    assert len(list(uploads_dir.iterdir())) == 0
    assert test_client.get("/api/reports").json()["count"] == 0

    fail_predict = test_client.post(
        "/api/predict?privacy_blur=true",
        files={"file": ("face_road.jpg", img_bytes, "image/jpeg")},
    )
    assert fail_predict.status_code == 503


def test_offline_sync_idempotency_and_pwa_assets(client):
    """Verify PWA endpoints and idempotent offline sync deduplication via client_report_id."""
    test_client, uploads_dir = client
    img_bytes = _make_road_test_image()

    assert test_client.get("/manifest.json").status_code == 200
    sw_res = test_client.get("/sw.js")
    assert sw_res.status_code == 200
    assert sw_res.headers.get("service-worker-allowed") == "/"

    for asset in [
        "/",
        "/manifest.json",
        "/css/styles.css",
        "/js/api.js",
        "/js/app.js",
        "/js/camera.js",
        "/js/dashboard.js",
        "/js/geo.js",
        "/js/live_tracker.js",
        "/js/offline_db.js",
    ]:
        assert test_client.get(asset).status_code == 200, f"PWA shell asset failed: {asset}"

    # First sync attempt
    r1 = test_client.post(
        "/api/reports",
        files={"file": ("offline.jpg", img_bytes, "image/jpeg")},
        data={
            "client_report_id": "offline-test-uuid-001",
            "source": "offline_sync",
            "notes": "Captured offline",
        },
    )
    assert r1.status_code == 201
    d1 = r1.json()
    assert d1["source"] == "offline_sync"
    assert d1["location_status"] == "awaiting_location"
    assert d1["client_report_id"] == "offline-test-uuid-001"

    media_count_after_first = len(list(uploads_dir.iterdir()))

    # Retry with exact same client_report_id -> must NOT duplicate report or files
    r2 = test_client.post(
        "/api/reports",
        files={"file": ("offline.jpg", img_bytes, "image/jpeg")},
        data={
            "client_report_id": "offline-test-uuid-001",
            "source": "offline_sync",
            "notes": "Captured offline",
        },
    )
    assert r2.status_code == 201
    d2 = r2.json()
    assert d2["id"] == d1["id"]
    assert len(list(uploads_dir.iterdir())) == media_count_after_first


def test_concurrent_offline_sync_race_handling(client, monkeypatch: pytest.MonkeyPatch):
    """Verify concurrent retries and IntegrityError races return the single existing report safely."""
    from concurrent.futures import ThreadPoolExecutor
    from backend import repository

    test_client, uploads_dir = client
    img_bytes = _make_road_test_image()

    # 1. Simulate 3 concurrent offline sync posts with identical client_report_id
    def _post_once(_idx: int):
        return test_client.post(
            "/api/reports",
            files={"file": ("race.jpg", img_bytes, "image/jpeg")},
            data={
                "client_report_id": "offline-race-uuid-999",
                "source": "offline_sync",
                "latitude": "12.9716",
                "longitude": "77.5946",
                "location_source": "gps",
            },
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(_post_once, range(3)))

    assert all(r.status_code == 201 for r in responses)
    ids = {r.json()["id"] for r in responses}
    assert len(ids) == 1
    assert test_client.get("/api/reports").json()["count"] == 1
    assert len(list(uploads_dir.iterdir())) == 2  # Exactly 1 _orig.jpg + 1 _seg.jpg

    # 2. Force pre-check miss so DB UNIQUE constraint IntegrityError branch is exercised directly
    original_find = repository.find_by_client_report_id
    calls = {"n": 0}

    def _miss_first_find(db, cid):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return original_find(db, cid)

    monkeypatch.setattr(repository, "find_by_client_report_id", _miss_first_find)
    r_race = _post_once(99)
    assert r_race.status_code == 201
    assert r_race.json()["id"] == next(iter(ids))
    assert len(list(uploads_dir.iterdir())) == 2


def test_onnx_export_parity_and_pt_integrity():
    """Verify separate ONNX model exists, passes checker, and preserves best_baseline.pt."""
    import hashlib
    import onnx
    import onnxruntime as ort
    from ultralytics import YOLO

    pt_sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    assert pt_sha == "83ec49acd1088eed2fa7ca2795376d0c84c19ba599858f6192c3becaf26b9155"

    onnx_path = MODEL_PATH.parent / "best_baseline.onnx"
    assert onnx_path.exists(), "Expected exported ONNX model at models/best_baseline.onnx"
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert len(sess.get_inputs()) == 1

    pt_model = YOLO(str(MODEL_PATH))
    ox_model = YOLO(str(onnx_path), task="segment")

    img = np.full((640, 640, 3), 90, dtype=np.uint8)
    import cv2
    cv2.ellipse(img, (320, 300), (90, 60), 0, 0, 360, (30, 30, 32), -1)

    pt_res = pt_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
    ox_res = ox_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
    pt_cls = pt_res.boxes.cls.tolist() if pt_res.boxes is not None else []
    ox_cls = ox_res.boxes.cls.tolist() if ox_res.boxes is not None else []
    assert pt_cls == ox_cls

