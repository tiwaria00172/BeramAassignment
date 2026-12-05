"""Central configuration for the BeRAM Road Damage Detection backend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_baseline.pt"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
FRONTEND_DIR = BASE_DIR / "frontend"
DATABASE_PATH = DATA_DIR / "beram.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

MODEL_BASELINE_METRICS = {
    "mask_map50": 0.6949,
    "mask_map50_95": 0.4139,
    "evaluation_note": "Evaluated on independent test set",
}

# BGR colors for OpenCV rendering and matching hex colors for UI consistency.
CLASS_COLORS_BGR = {
    "pothole": (68, 68, 239),   # Coral Red (#ef4444)
    "crack": (11, 158, 245),    # Amber Gold (#f59e0b)
}
DEFAULT_CLASS_COLOR_BGR = (234, 179, 8)
