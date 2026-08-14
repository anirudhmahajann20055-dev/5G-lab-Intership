from ultralytics import YOLO
import cv2
import time
import csv
import os

# ==============================
# SETTINGS
# ==============================

MODEL_PATH = "runs/detect/train-2/weights/best.pt"
DURATION = 60

# ==============================
# LOAD MODEL
# ==============================

print("Loading model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Classes:", model.names)

# ==============================
# CAMERA
# ==============================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
camera_fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Resolution: {width} x {height}")
print(f"Camera FPS: {camera_fps}")

# ==============================
# OUTPUT FOLDER
# ==============================

output_folder = "live_evaluation"

os.makedirs(output_folder, exist_ok=True)

csv_path = os.path.join(
    output_folder,
    "60_second_evaluation.csv"
)

# ==============================
# VARIABLES
# ==============================

start_time = time.time()

frames_processed = 0
total_detections = 0
confidence_sum = 0

class_counts = {
    0: 0,
    1: 0,
    2: 0
}

# ==============================
# CSV FILE
# ==============================

csv_file = open(
    csv_path,
    "w",
    newline=""
)

writer = csv.writer(csv_file)

writer.writerow([
    "Time",
    "Frame",
    "Class_ID",
    "Class_Name",
    "Confidence"
])

# ==============================
# EVALUATION
# ==============================

print("\nStarting 60-second evaluation...")
print("Press Q to stop early.\n")

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    frames_processed += 1

    results = model.predict(
        source=frame,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    if result.boxes is not None:

        for box in result.boxes:

            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            total_detections += 1
            confidence_sum += confidence

            if class_id in class_counts:
                class_counts[class_id] += 1

            elapsed = time.time() - start_time

            writer.writerow([
                round(elapsed, 2),
                frames_processed,
                class_id,
                class_name,
                round(confidence, 4)
            ])

    # Display YOLO annotations
    annotated_frame = result.plot()

    elapsed = time.time() - start_time
    remaining = max(0, DURATION - elapsed)

    cv2.putText(
        annotated_frame,
        f"Time: {elapsed:.1f}s / {DURATION}s",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Detections: {total_detections}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "60 Second Mask Recognition Evaluation",
        annotated_frame
    )

    # Stop after 60 seconds
    if elapsed >= DURATION:
        break

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==============================
# FINISH
# ==============================

end_time = time.time()

actual_duration = end_time - start_time

cap.release()
cv2.destroyAllWindows()
csv_file.close()

# ==============================
# CALCULATE RESULTS
# ==============================

average_fps = frames_processed / actual_duration

if total_detections > 0:
    average_confidence = confidence_sum / total_detections
else:
    average_confidence = 0

print("\n")
print("=" * 50)
print("60-SECOND LIVE EVALUATION RESULTS")
print("=" * 50)

print(f"Evaluation Duration : {actual_duration:.2f} seconds")
print(f"Frames Processed    : {frames_processed}")
print(f"Average Processing FPS : {average_fps:.2f}")
print(f"Camera FPS          : {camera_fps:.2f}")
print(f"Total Detections    : {total_detections}")
print(f"Average Confidence  : {average_confidence * 100:.2f}%")

print("\nDetection Counts:")

print(
    f"Masque      : {class_counts[0]}"
)

print(
    f"Notcorrect  : {class_counts[1]}"
)

print(
    f"PasMasque   : {class_counts[2]}"
)

print("\nCSV saved to:")
print(csv_path)

print("=" * 50)