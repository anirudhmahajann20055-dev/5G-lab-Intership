import cv2
import time
import csv
import os
from ultralytics import YOLO
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = r"C:\Users\Aniru\OneDrive\Desktop\mask recognition\runs\detect\train-2\weights\best.pt"

# 30 seconds for EACH condition
TEST_DURATION = 30

OUTPUT_FOLDER = "proper_evaluation"

# ============================================================
# DISPLAY CLASSES
# ============================================================

CLASS_NAMES = {
    0: "mask detected",
    1: "face not detected",
    2: "mask not detected"
}

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 65)
print("       PROPER MASK RECOGNITION EVALUATION")
print("=" * 65)

print("\nLoading model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Original model classes:")
print(model.names)

# ============================================================
# OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "ground_truth_results.csv"
)

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "evaluation_summary.csv"
)

# ============================================================
# OPEN CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("\nERROR: Could not open camera.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nCamera opened successfully.")

# ============================================================
# THREE TESTS
# ============================================================

tests = [
    (0, "MASK DETECTED", "Wear your mask correctly."),
    (2, "MASK NOT DETECTED", "Remove your mask."),
    (1, "FACE NOT DETECTED", "Move your face away from the camera.")
]

# ============================================================
# STORAGE
# ============================================================

all_ground_truth = []
all_predictions = []
confidence_values = []
csv_rows = []

total_frames = 0
total_detections = 0

# ============================================================
# RUN TESTS
# ============================================================

for ground_truth, test_name, instruction in tests:

    print("\n" + "=" * 65)
    print(f"TEST: {test_name}")
    print(instruction)
    print("Duration: 30 seconds")
    print("=" * 65)

    print("\nStarting in 3 seconds...")
    time.sleep(3)

    start_time = time.time()

    test_frames = 0
    test_detections = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            print("ERROR: Could not read camera.")
            break

        elapsed = time.time() - start_time

        total_frames += 1
        test_frames += 1

        # ----------------------------------------------------
        # YOLO DETECTION
        # ----------------------------------------------------

        results = model(frame, verbose=False)

        result = results[0]

        best_class = None
        best_confidence = 0.0

        # ----------------------------------------------------
        # FIND HIGHEST CONFIDENCE DETECTION
        # ----------------------------------------------------

        if result.boxes is not None and len(result.boxes) > 0:

            for box in result.boxes:

                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                if confidence > best_confidence:
                    best_confidence = confidence
                    best_class = class_id

        # ----------------------------------------------------
        # RECORD PREDICTION
        # ----------------------------------------------------

        if best_class is not None:

            prediction = best_class

            all_ground_truth.append(ground_truth)
            all_predictions.append(prediction)

            confidence_values.append(best_confidence)

            total_detections += 1
            test_detections += 1

            csv_rows.append([
                test_name,
                test_frames,
                round(elapsed, 2),
                ground_truth,
                CLASS_NAMES[ground_truth],
                prediction,
                CLASS_NAMES.get(
                    prediction,
                    "unknown"
                ),
                round(best_confidence, 4)
            ])

        # ----------------------------------------------------
        # DRAW ALL DETECTIONS
        # ----------------------------------------------------

        if result.boxes is not None:

            for box in result.boxes:

                x1, y1, x2, y2 = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                label = CLASS_NAMES.get(
                    class_id,
                    "unknown"
                )

                text = (
                    f"{label} "
                    f"{confidence * 100:.1f}%"
                )

                # Colors
                if class_id == 0:
                    color = (0, 255, 0)

                elif class_id == 1:
                    color = (0, 255, 255)

                else:
                    color = (0, 0, 255)

                # Bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Label
                cv2.putText(
                    frame,
                    text,
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2
                )

        # ----------------------------------------------------
        # GROUND TRUTH DISPLAY
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"GROUND TRUTH: {test_name}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # TIMER
        # ----------------------------------------------------

        remaining = max(
            0,
            TEST_DURATION - elapsed
        )

        cv2.putText(
            frame,
            f"Time: {remaining:.1f}s",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # SHOW CAMERA
        # ----------------------------------------------------

        cv2.imshow(
            "Mask Recognition Evaluation",
            frame
        )

        # ----------------------------------------------------
        # STOP AFTER 30 SECONDS
        # ----------------------------------------------------

        if elapsed >= TEST_DURATION:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):

            print("\nEvaluation stopped.")

            cap.release()
            cv2.destroyAllWindows()
            exit()

    print(
        f"Completed: {test_frames} frames, "
        f"{test_detections} detections"
    )

# ============================================================
# CLOSE CAMERA
# ============================================================

cap.release()
cv2.destroyAllWindows()

# ============================================================
# CHECK DATA
# ============================================================

if len(all_predictions) == 0:

    print("\nERROR: No detections recorded.")
    exit()

# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    all_ground_truth,
    all_predictions
)

precision = precision_score(
    all_ground_truth,
    all_predictions,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_ground_truth,
    all_predictions,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_ground_truth,
    all_predictions,
    labels=[0, 1, 2],
    average="macro",
    zero_division=0
)

confusion = confusion_matrix(
    all_ground_truth,
    all_predictions,
    labels=[0, 1, 2]
)

average_confidence = (
    sum(confidence_values)
    / len(confidence_values)
)

# ============================================================
# SAVE DETAILED CSV
# ============================================================

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Test",
        "Frame",
        "Time",
        "Ground Truth ID",
        "Ground Truth",
        "Prediction ID",
        "Prediction",
        "Confidence"
    ])

    writer.writerows(csv_rows)

# ============================================================
# SAVE SUMMARY CSV
# ============================================================

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(["Metric", "Value"])

    writer.writerow([
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    ])

    writer.writerow([
        "Precision",
        f"{precision * 100:.2f}%"
    ])

    writer.writerow([
        "Recall",
        f"{recall * 100:.2f}%"
    ])

    writer.writerow([
        "F1 Score",
        f"{f1 * 100:.2f}%"
    ])

    writer.writerow([
        "Average Confidence",
        f"{average_confidence * 100:.2f}%"
    ])

    writer.writerow([
        "Total Frames",
        total_frames
    ])

    writer.writerow([
        "Total Detections",
        total_detections
    ])

# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 65)
print("                    FINAL RESULTS")
print("=" * 65)

print(
    f"\nAccuracy           : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Precision          : "
    f"{precision * 100:.2f}%"
)

print(
    f"Recall             : "
    f"{recall * 100:.2f}%"
)

print(
    f"F1-Score           : "
    f"{f1 * 100:.2f}%"
)

print(
    f"Average Confidence : "
    f"{average_confidence * 100:.2f}%"
)

print(
    f"Total Frames       : "
    f"{total_frames}"
)

print(
    f"Total Detections   : "
    f"{total_detections}"
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")
print("CONFUSION MATRIX")
print("-" * 65)

print(
    "Actual \\ Predicted     Mask    Face    NoMask"
)

print(
    f"Mask detected          "
    f"{confusion[0][0]:<8}"
    f"{confusion[0][1]:<8}"
    f"{confusion[0][2]}"
)

print(
    f"Face not detected      "
    f"{confusion[1][0]:<8}"
    f"{confusion[1][1]:<8}"
    f"{confusion[1][2]}"
)

print(
    f"Mask not detected      "
    f"{confusion[2][0]:<8}"
    f"{confusion[2][1]:<8}"
    f"{confusion[2][2]}"
)

# ============================================================
# FILE LOCATIONS
# ============================================================

print("\n")
print("Files saved:")
print(
    f"1. {csv_path}"
)

print(
    f"2. {summary_path}"
)

print("\n")
print("=" * 65)
print("                 EVALUATION COMPLETE")
print("=" * 65)