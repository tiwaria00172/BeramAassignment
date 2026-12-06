"""Central configuration for the BeRAM Road Damage Detection System."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_baseline.pt"
DATA_DIR = Path(os.getenv("BERAM_DATA_DIR", str(BASE_DIR / "data")))
UPLOADS_DIR = DATA_DIR / "uploads"
FRONTEND_DIR = BASE_DIR / "frontend"
DATABASE_PATH = DATA_DIR / "beram.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATABASE_PATH.as_posix()}")

DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_PREDICT_IMGSZ = 640
DEFAULT_LIVE_IMGSZ = 480
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

# Tracking & duplicate-prevention defaults
DEFAULT_CONFIRM_FRAMES = 3
DEFAULT_DUPLICATE_RADIUS_M = 15.0
DEFAULT_DUPLICATE_WINDOW_S = 120.0

REPORT_STATUSES = ("Pending Review", "Verified", "Resolved", "Rejected")

MODEL_BASELINE_METRICS = {
    "mask_map50": 0.6949,
    "mask_map50_95": 0.4139,
    "pothole_mask_map50": 0.9350,
    "crack_mask_map50": 0.4550,
    "evaluation_note": "Evaluated on independent test set",
}

# BGR colors for OpenCV rendering (consistent with UI red/amber palette).
CLASS_COLORS_BGR = {
    "pothole": (68, 68, 239),   # Coral Red (#ef4444)
    "crack": (11, 158, 245),    # Amber Gold (#f59e0b)
}
DEFAULT_CLASS_COLOR_BGR = (234, 179, 8)
