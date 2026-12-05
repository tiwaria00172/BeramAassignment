"""Automated API and real-model segmentation tests for BeRAM Road Damage Detection System."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend import main as app_main
from backend.config import MODEL_PATH
from backend.database import Base, get_db


def _make_road_test_image(width: int = 640, height: int = 480) -> bytes:
    """Create a synthetic asphalt-like JPEG image in memory for endpoint testing."""
    rng = np.random.default_rng(42)
    noise = rng.integers(75, 105, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(noise, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Draw dark pothole-like oval and crack-like jagged line so image has realistic contrast.
    draw.ellipse((200, 180, 340, 290), fill=(32, 32, 34), outline=(55, 55, 58), width=4)
    draw.line([(80, 380), (190, 350), (310, 365), (470, 330)], fill=(25, 25, 25), width=5)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated FastAPI TestClient with a temporary SQLite DB and uploads folder."""
    test_db_path = tmp_path / "test_beram.db"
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
    monkeypatch.setattr(app_main, "init_db", lambda: Base.metadata.create_all(bind=test_engine))
    app_main.app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app_main.app) as test_client:
        yield test_client, test_uploads_dir

    app_main.app.dependency_overrides.clear()
    test_engine.dispose()


def test_existing_model_weights_untouched():
    assert MODEL_PATH.exists()
    assert MODEL_PATH.stat().st_size == 23841716


def test_health_and_frontend(client):
    test_client, _ = client
    res = test_client.get("/health")
    assert res.status_code == 200
    payload = res.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["model_task"] == "segment"
    assert payload["classes"] == {"0": "pothole", "1": "crack"}
    assert payload["database_ok"] is True

    root_res = test_client.get("/")
    assert root_res.status_code == 200
    assert "BeRAM Road Damage Detection System" in root_res.text


def test_predict_endpoint_valid_and_invalid(client):
    test_client, _ = client
    img_bytes = _make_road_test_image()

    res = test_client.post(
        "/predict?conf=0.25",
        files={"file": ("road.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["image_width"] == 640
    assert data["image_height"] == 480
    assert data["annotated_image_base64"].startswith("data:image/jpeg;base64,")
    assert isinstance(data["detections"], list)
    assert data["total_detections"] == len(data["detections"])
    for det in data["detections"]:
        assert det["class_name"] in {"pothole", "crack"}
        assert "mask_polygon" in det
        assert len(det["bbox"]) == 4

    bad_res = test_client.post(
        "/predict",
        files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
    )
    assert bad_res.status_code == 400


def test_reports_lifecycle_and_filters(client):
    test_client, uploads_dir = client
    img_bytes = _make_road_test_image()

    # Mismatched coordinates should fail validation.
    bad_geo = test_client.post(
        "/reports",
        files={"file": ("road.jpg", img_bytes, "image/jpeg")},
        data={"latitude": "12.9716"},
    )
    assert bad_geo.status_code == 422

    create_res = test_client.post(
        "/reports",
        files={"file": ("road.jpg", img_bytes, "image/jpeg")},
        data={
            "latitude": "12.9716",
            "longitude": "77.5946",
            "location_source": "gps",
            "notes": "Main intersection pothole check",
            "conf": "0.25",
        },
    )
    assert create_res.status_code == 201
    created = create_res.json()
    report_id = created["id"]
    assert created["latitude"] == pytest.approx(12.9716)
    assert created["longitude"] == pytest.approx(77.5946)
    assert created["location_source"] == "gps"
    assert created["notes"] == "Main intersection pothole check"

    orig_file = uploads_dir / created["original_image_url"].split("/media/")[-1]
    seg_file = uploads_dir / created["annotated_image_url"].split("/media/")[-1]
    assert orig_file.exists()
    assert seg_file.exists()

    list_res = test_client.get("/reports?damage_type=all")
    assert list_res.status_code == 200
    assert list_res.json()["count"] == 1

    stats_res = test_client.get("/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert stats["total_reports"] == 1
    assert stats["geotagged_reports"] == 1

    get_res = test_client.get(f"/reports/{report_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == report_id

    del_res = test_client.delete(f"/reports/{report_id}")
    assert del_res.status_code == 204
    assert not orig_file.exists()
    assert not seg_file.exists()

    missing_res = test_client.get(f"/reports/{report_id}")
    assert missing_res.status_code == 404


def test_segmentation_mask_extraction_and_overlay():
    """Verify polygon mask extraction, area/coverage math, and OpenCV overlay rendering."""
    import torch
    from types import SimpleNamespace
    from backend.inference import RoadDamageSegmenter

    seg = RoadDamageSegmenter(model_path=MODEL_PATH)
    seg.classes = {0: "pothole", 1: "crack"}

    mask_tensor = torch.zeros((1, 480, 640), dtype=torch.float32)
    mask_tensor[0, 100:200, 150:300] = 1.0  # 100 * 150 = 15,000 px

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

