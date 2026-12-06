# BeRAM Road Damage Segmentation — Training & Evaluation Report

## A. Project Overview

**BeRAM – AI-Powered Real-Time Road Damage Detection & Automatic Reporting System** uses a custom-trained **YOLOv8s-seg** instance segmentation model to detect and segment **potholes** and **road cracks** from smartphone camera streams and uploaded road imagery. The trained weights are stored at `models/best_baseline.pt` (preserved unchanged; also mirrored as `best.pt` for CLI compatibility) and integrated into a FastAPI + SQLite + Leaflet web application deployed at `https://beram-road-damage.onrender.com/`.

---

## B. Dataset Information

The training dataset combines two road-surface damage sources totaling **1,317 image-label pairs** with YOLO segmentation polygon annotations:

| Source Dataset | Image Count | Target Class | Notes |
| --- | ---: | --- | --- |
| Roboflow Pothole Image Segmentation | 780 | `pothole` (`0`) | Polygon segmentation annotations |
| DeepCrack | 537 | `crack` (`1`) | Pixel/polygon crack segmentation |
| **Total Combined Dataset** | **1,317** | **2 classes** | Split into train / val / test |

### Dataset Split & Class Mapping

| Split | Image-Label Pairs | Share |
| --- | ---: | ---: |
| Training | 921 | ~70% |
| Validation | 263 | ~20% |
| Independent Testing | 133 | ~10% |
| **Total** | **1,317** | **100%** |

- **Class Mapping**:
  - `0`: `pothole`
  - `1`: `crack`

---

## C. Training Configuration & Checkpoint Metadata

Training was performed in Google Colab on an **NVIDIA Tesla T4** GPU (`device: '0'`). The following exact parameters and validation metrics were recorded inside `models/best_baseline.pt` (`date: 2026-12-05T17:45:40.447213+00:00`, `ultralytics: 8.4.227`):

| Parameter | Value |
| --- | --- |
| Base Architecture | `yolov8s-seg.pt` (`task: segment`) |
| Initialization | Pretrained (`pretrained: True`) |
| Epochs | `50` |
| Image Size (`imgsz`) | `640` |
| Batch Size | `8` |
| Optimizer | `AdamW` (`lr0: 0.001667`, `lrf: 0.01`, `weight_decay: 0.0005`, `momentum: 0.937`) |
| Seed / Determinism | `seed: 42`, `deterministic: True` |
| Mixed Precision (`amp`) | `True` |
| Augmentations | `mosaic: 1.0`, `close_mosaic: 10`, `fliplr: 0.5`, `hsv_s: 0.7`, `hsv_v: 0.4`, `scale: 0.5`, `translate: 0.1`, `erasing: 0.4` |
| Original Colab Data Config | `/content/drive/MyDrive/BeRAM_Project/datasets/processed_v1/data.yaml` |
| Original Colab Run Directory | `/content/drive/MyDrive/BeRAM_Project/runs/yolov8s_seg_pothole_crack` |
| Checkpoint SHA-256 | `83ec49acd1088eed2fa7ca2795376d0c84c19ba599858f6192c3becaf26b9155` |

### Validation Metrics Recorded in Checkpoint (`train_metrics`)

| Metric | Value |
| --- | ---: |
| Box Precision | `0.79466` |
| Box Recall | `0.67075` |
| Box mAP@50 | `0.73863` |
| Box mAP@50-95 | `0.49186` |
| **Mask Precision** | `0.79432` |
| **Mask Recall** | `0.66883` |
| **Mask mAP@50** | `0.72947` |
| **Mask mAP@50-95** | `0.41206` |
| Validation Box / Seg / Cls / DFL Loss | `1.17425` / `1.47824` / `0.96629` / `1.19362` |

---

## D. Independent Test Set Evaluation Results (133 Test Images)

| Scope | Mask Precision | Mask Recall | Mask mAP@50 | Mask mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| **Overall (All Classes)** | **0.772** | **0.655** | **0.6949 (69.49%)** | **0.4139 (41.39%)** |
| **Pothole (`0`)** | **0.911** | **0.880** | **0.935 (93.50%)** | **0.656 (65.60%)** |
| **Crack (`1`)** | **0.633** | **0.431** | **0.455 (45.50%)** | **0.172 (17.20%)** |

---

## E. Training & Independent Testing Methodology

1. **Dataset Consolidation**: Combined 780 pothole segmentation images and 537 DeepCrack images into a unified 2-class YOLO polygon segmentation dataset (`0=pothole`, `1=crack`), then partitioned into 921 training, 263 validation, and 133 held-out test images.
2. **Model Fine-Tuning**: Initialized from `yolov8s-seg.pt` pretrained weights and trained for 50 epochs at `640x640` resolution (`batch=8`, `AdamW`, `amp=True`, `seed=42`), saving `best_baseline.pt` based on validation fitness (`0.90392`).
3. **Independent Evaluation**: Evaluated the frozen `best_baseline.pt` checkpoint on the unseen 133-image test split to measure per-class and overall Mask Precision, Recall, mAP@50, and mAP@50-95.
4. **Production Integration**: Loaded `models/best_baseline.pt` read-only inside FastAPI (`backend/inference.py`) without retraining or weight alteration, preserving segmentation polygon outputs (`results[0].masks.xy`) for real-time overlay and database storage.

---

## F. Model Limitations & Future Improvements

### Observed Limitations
- **Crack Segmentation Recall (`0.431`) & mAP@50-95 (`0.172`)**: Thin, low-contrast, or shadowed hairline cracks are substantially harder to delineate cleanly than potholes (`0.935` Mask mAP@50), especially under motion blur or variable lighting.
- **CPU Inference Latency**: On CPU-only servers (such as standard free/starter web containers without GPU), inference averages ~106 ms/frame locally at `imgsz=480`, and network round-trip latency lowers achievable FPS on cellular connections.
- **2D Visual Inspection Only**: Segmentation mask pixel area estimates visual screen coverage rather than physical depth or metric dimensions (which would require calibrated camera extrinsics or stereo/LiDAR depth).
- **Field Testing**: Physical 500-metre continuous road testing and sustained production cloud reliability have not yet been verified.

### Future Improvements
- Expand and augment crack training samples (wet pavement, shadows, repaired tar seams, night/glare conditions) and experiment with higher-resolution tiling or `yolov8m-seg` / `yolo11s-seg` baselines.
- Export to ONNX / TensorRT on edge/GPU targets for higher frame rates.
- Add severity scoring calibrated with camera mounting height/angle.

---

## G. Training Deliverables Inventory

All required training deliverables are present and verified in `training_outputs/`:

- `best.pt` — exact copy of `models/best_baseline.pt` (`23,841,716` bytes, SHA-256 `83ec49acd1088eed2fa7ca2795376d0c84c19ba599858f6192c3becaf26b9155`)
- `results.png` — 50-epoch training & validation loss/mAP curves
- `confusion_matrix.png` — validation confusion matrix (`pothole`, `crack`, `background`)
- `val_predictions.jpg` — validation segmentation mask predictions collage
- `training_report.md` — this training & evaluation report
- `test_metrics.txt` — summary of independent test-set evaluation metrics
- `model_info.txt` — checkpoint metadata extracted from `best_baseline.pt`

### Visual Artifacts

![Training Curves](results.png)

![Confusion Matrix](confusion_matrix.png)

![Validation Predictions](val_predictions.jpg)

---

## H. Dataset References & Licensing

1. **Roboflow Pothole Image Segmentation Dataset**
   - Source: https://universe.roboflow.com/project-uyrxf/pothole-image-segmentation-hmej6/dataset/1
   - Licence: **CC BY 4.0**
2. **DeepCrack Dataset**
   - Citation: Liu, Y., Yao, J., Lu, X., Xie, R., & Li, L. (2019). *DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation*. **Neurocomputing**, 338, 139–153.
   - DOI: https://doi.org/10.1016/j.neucom.2019.01.036
   - Redistribution Notice: Raw dataset files are not redistributed in this repository; refer to the original publication/repository for usage and redistribution terms.
