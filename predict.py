
from ultralytics import YOLO
import cv2
import argparse
from pathlib import Path

# Model path
MODEL_PATH = "models/best.pt"

# Class names
CLASS_NAMES = {
    0: "Pothole",
    1: "Crack"
}


def predict(image_path):

    # Load trained segmentation model
    model = YOLO(MODEL_PATH)

    # Run prediction
    results = model.predict(
        source=image_path,
        imgsz=640,
        conf=0.25,
        save=True
    )

    for result in results:

        print("\nDetected Road Damage:")

        if result.boxes is None or len(result.boxes) == 0:
            print("No road damage detected.")
            continue

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = CLASS_NAMES.get(
                class_id, "Unknown"
            )

            print(
                f"{class_name}: "
                f"{confidence * 100:.2f}% confidence"
            )

    print("\nPrediction completed!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Road Damage Detection using YOLOv8 Segmentation"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Path to input road image"
    )

    args = parser.parse_args()

    if not Path(args.source).exists():
        raise FileNotFoundError(
            f"Image not found: {args.source}"
        )

    predict(args.source)
