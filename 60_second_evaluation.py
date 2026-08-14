import cv2
import time
import csv
import os
from collections import Counter
from ultralytics import YOLO

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = r"C:\Users\Aniru\OneDrive\Desktop\mask recognition\runs\detect\train-2\weights\best.pt"

EVALUATION_TIME = 60

OUTPUT_FOLDER = "60_second_evaluation"

# ============================================================
# DISPLAY LABELS
# ============================================================

DISPLAY_CLASSES = {
    0: "mask detected",
    1: "face not detected",
    2: "mask not detected"
}

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("       60-SECOND MASK RECOGNITION EVALUATION")
print("=" * 60)

print("\nLoading model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Model classes:")
print(model.names)

# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "evaluation_detections.csv"
)

# ============================================================
# OPEN CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("\nERROR: Camera could not be opened.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

camera_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"\nResolution: {width} x {height}")
print(f"Camera FPS: {camera_fps}")

print("\nStarting evaluation in 3 seconds...")

time.sleep(3)

# ============================================================
# VARIABLES
# ============================================================

start_time = time.time()

frames_processed = 0
total_detections = 0

confidence_values = []

class_counter = Counter()

fps_values = []

csv_data = []

# ============================================================
# EVALUATION LOOP
# ============================================================

print("\nEvaluation started!")
print("Please test:")
print("1. Mask correctly")
print("2. No mask")
print("3. Face not visible")
print("\nEvaluation will automatically stop after 60 seconds.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read frame.")
        break

    frame_start = time.time()

    # --------------------------------------------------------
    # YOLO prediction
    # --------------------------------------------------------

    results = model(frame, verbose=False)

    result = results[0]

    frames_processed += 1

    current_time = time.time()

    elapsed_time = current_time - start_time

    # --------------------------------------------------------
    # Process detections
    # --------------------------------------------------------

    frame_detections = 0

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

            label = DISPLAY_CLASSES.get(
                class_id,
                "unknown"
            )

            # ------------------------------------------------
            # Statistics
            # ------------------------------------------------

            total_detections += 1

            frame_detections += 1

            confidence_values.append(confidence)

            class_counter[label] += 1

            # ------------------------------------------------
            # CSV data
            # ------------------------------------------------

            csv_data.append([
                frames_processed,
                round(elapsed_time, 2),
                class_id,
                label,
                round(confidence, 4)
            ])

            # ------------------------------------------------
            # Colors
            # ------------------------------------------------

            if class_id == 0:
                color = (0, 255, 0)

            elif class_id == 2:
                color = (0, 0, 255)

            else:
                color = (0, 255, 255)

            # ------------------------------------------------
            # Draw bounding box
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # ------------------------------------------------
            # Draw label
            # ------------------------------------------------

            text = f"{label} {confidence * 100:.1f}%"

            cv2.putText(
                frame,
                text,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

    # --------------------------------------------------------
    # Calculate current FPS
    # --------------------------------------------------------

    processing_time = time.time() - frame_start

    if processing_time > 0:
        current_fps = 1 / processing_time
        fps_values.append(current_fps)

    # --------------------------------------------------------
    # Display timer
    # --------------------------------------------------------

    remaining = max(
        0,
        EVALUATION_TIME - elapsed_time
    )

    cv2.putText(
        frame,
        f"Evaluation: {remaining:.1f}s",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Display detections
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Detections: {total_detections}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # --------------------------------------------------------
    # Show camera
    # --------------------------------------------------------

    cv2.imshow(
        "60 Second Mask Recognition Evaluation",
        frame
    )

    # --------------------------------------------------------
    # Stop after 60 seconds
    # --------------------------------------------------------

    if elapsed_time >= EVALUATION_TIME:
        break

    # Press Q to stop early
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("\nEvaluation stopped manually.")
        break

# ============================================================
# CLOSE CAMERA
# ============================================================

cap.release()
cv2.destroyAllWindows()

# ============================================================
# CALCULATE METRICS
# ============================================================

end_time = time.time()

actual_duration = end_time - start_time

average_fps = (
    frames_processed / actual_duration
    if actual_duration > 0
    else 0
)

average_confidence = (
    sum(confidence_values) / len(confidence_values)
    if confidence_values
    else 0
)

# ============================================================
# SAVE CSV
# ============================================================

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Time (seconds)",
        "Class ID",
        "Label",
        "Confidence"
    ])

    writer.writerows(csv_data)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("             EVALUATION RESULTS")
print("=" * 60)

print(f"\nEvaluation Duration : {actual_duration:.2f} seconds")

print(f"Frames Processed    : {frames_processed}")

print(f"Average FPS         : {average_fps:.2f}")

print(f"Total Detections    : {total_detections}")

print(
    f"Average Confidence  : "
    f"{average_confidence * 100:.2f}%"
)

print("\nDetection Counts:")

for label in [
    "mask detected",
    "mask not detected",
    "face not detected"
]:

    print(
        f"  {label:<20}: "
        f"{class_counter[label]}"
    )

print("\nCSV file saved to:")

print(csv_path)

print("\n")
print("=" * 60)
print("             EVALUATION COMPLETE")
print("=" * 60)