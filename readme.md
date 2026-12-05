# Road Damage Detection Using YOLOv8 Segmentation

An AI-powered road damage detection system that identifies and segments **potholes and road cracks** using computer vision.

## Project Overview

This project uses a custom-trained YOLOv8 segmentation model to detect road damage from images and, eventually, live camera input.

The goal is to help identify damaged road sections and support road maintenance through GPS-tagged reports and a visual dashboard.

## Classes

| Class ID | Class |
|---|---|
| 0 | Pothole |
| 1 | Crack |

## Dataset

Two datasets are combined for training:

- **Pothole Image Segmentation:** 780 images
- **DeepCrack:** 537 images

**Total:** 1,317 image-label pairs.

| Split | Images |
|---|---:|
| Training | 921 |
| Validation | 263 |
| Testing | 133 |

The dataset uses YOLO segmentation polygon annotations.

## Model & Technologies

- **Model:** YOLOv8s-seg
- **Framework:** Ultralytics
- **Language:** Python
- **Training:** Google Colab
- **GPU:** NVIDIA Tesla T4
- **Computer Vision:** OpenCV
- **Planned API:** FastAPI
- **Planned Dashboard:** Web-based interface

## Project Features

- Pothole detection and segmentation
- Road crack detection and segmentation
- Live camera-based detection
- GPS-tagged damage reports
- Duplicate report handling
- Interactive road damage map

## Project Status

Currently developing the custom segmentation model. API integration, live camera detection, GPS reporting, and dashboard deployment are planned next.

## Repository Structure

```text
BeRAM-Road-Damage-Detection/
│
├── datasets/
├── notebooks/
├── models/
├── api/
├── dashboard/
├── results/
├── requirements.txt
└── README.md
```

## Dataset Acknowledgements

**DeepCrack:**

Liu, Y. et al. (2019). *DeepCrack: A Deep Hierarchical Feature Learning Architecture for Crack Segmentation*. Neurocomputing, 338, 139–153.

DOI: https://doi.org/10.1016/j.neucom.2019.01.036

**Pothole Dataset:**

[Roboflow Pothole Image Segmentation Dataset](https://universe.roboflow.com/project-uyrxf/pothole-image-segmentation-hmej6/dataset/1) — CC BY 4.0.

## Objective

To develop a practical AI-based road monitoring system that can automatically identify road damage and assist in improving road safety and maintenance.
