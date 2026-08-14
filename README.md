# Mask Recognition Using YOLO

## Project Overview

This project implements a YOLO-based real-time mask recognition system for detecting whether a person is wearing a face mask correctly.

The system is designed to recognize three categories:

- Masque
- Notcorrect
- PasMasque

The project includes model training, validation, evaluation, webcam detection, and RTSP-based live mask detection.

## Objectives

- Detect faces and identify mask-wearing conditions.
- Classify mask usage into three categories.
- Evaluate the trained YOLO model using standard object detection metrics.
- Support real-time detection through webcam and RTSP video streams.
- Analyze model performance using Precision, Recall, F1-Score and mAP.

## Classes

| Class | Description |
|---|---|
| Masque | Person wearing a mask |
| Notcorrect | Person wearing a mask incorrectly |
| PasMasque | Person not wearing a mask |

## Technologies Used

- Python
- YOLO
- Ultralytics
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Roboflow
- Computer Vision

## Model Evaluation

The model was evaluated using the following metrics:

| Metric | Result |
|---|---:|
| Precision | 82.69% |
| Recall | 72.02% |
| F1-Score | 76.99% |
| mAP@50 | 78.54% |
| mAP@50-95 | 52.57% |

### Per-Class Results

| Class | Precision | Recall | AP@50 | AP@50-95 |
|---|---:|---:|---:|---:|
| Masque | 81.54% | 70.98% | 80.04% | 44.77% |
| Notcorrect | 79.13% | 57.69% | 62.93% | 36.37% |
| PasMasque | 87.41% | 87.38% | 92.66% | 76.55% |

## Training

The model was initially trained for 27 epochs. Training is being continued from the saved checkpoint with the objective of reaching a total of 50 epochs.

The trained model checkpoint is maintained locally and is not included in this repository.

## Project Files

- `60_second_evaluation.py` — Evaluation script
- `live_evaluation.py` — Live evaluation
- `ground_truth_evaluation.py` — Ground-truth based evaluation
- `model_evaluation.py` — Model evaluation
- `validation.py` — Validation
- `webcam.py` — Webcam-based detection
- `rtsp_mask_detection.py` — RTSP stream mask detection
- `data.yaml` — Dataset configuration

## Real-Time Detection

The project supports real-time mask recognition using:

1. Webcam input
2. RTSP camera streams

The RTSP implementation can be used for surveillance-camera based mask detection.

## Evaluation Metrics

### Precision

Precision measures how many of the detections made by the model were correct.

### Recall

Recall measures how many of the actual objects were successfully detected.

### F1-Score

F1-Score provides a balance between Precision and Recall.

### mAP@50

mAP@50 measures mean Average Precision using an IoU threshold of 0.50.

### mAP@50-95

mAP@50-95 evaluates detection performance over multiple IoU thresholds and is a stricter evaluation metric.

## Future Improvements

- Increase training epochs.
- Improve recall for the `Notcorrect` class.
- Increase mAP@50-95.
- Add more diverse training images.
- Improve detection under low-light conditions.
- Optimize the model for real-time deployment.
- Add more robust RTSP camera support.

## Project Status

Current model evaluation:

- Precision: 82.69%
- Recall: 72.02%
- F1-Score: 76.99%
- mAP@50: 78.54%
- mAP@50-95: 52.57%

Further training and optimization are in progress.
