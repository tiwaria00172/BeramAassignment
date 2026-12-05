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
