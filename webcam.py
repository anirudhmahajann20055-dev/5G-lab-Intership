import cv2
from ultralytics import YOLO

# ============================================================
# MASK RECOGNITION WEBCAM
# ============================================================

# Correct path to your trained model
MODEL_PATH = r"C:\Users\Aniru\OneDrive\Desktop\mask recognition\runs\detect\train-2\weights\best.pt"

print("Loading model...")

# Load YOLO model
model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("Original model classes:")
print(model.names)

# ============================================================
# DISPLAY LABELS
# ============================================================

DISPLAY_CLASSES = {
    0: "mask detected",
    1: "face not detected",
    2: "mask not detected"
}

# ============================================================
# OPEN CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

# Camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera started.")
print("Press Q to close.")

# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    result = results[0]

    # ========================================================
    # PROCESS DETECTIONS
    # ========================================================

    if result.boxes is not None:

        for box in result.boxes:

            # Coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Confidence
            confidence = float(box.conf[0])

            # Class ID
            class_id = int(box.cls[0])

            # Display label
            label = DISPLAY_CLASSES.get(
                class_id,
                "unknown"
            )

            # Label with confidence
            text = f"{label} {confidence * 100:.1f}%"

            # =================================================
            # COLORS
            # =================================================

            if class_id == 0:
                # Mask detected
                color = (0, 255, 0)

            elif class_id == 2:
                # Mask not detected
                color = (0, 0, 255)

            else:
                # Face not detected
                color = (0, 255, 255)

            # =================================================
            # DRAW BOUNDING BOX
            # =================================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # =================================================
            # DRAW LABEL
            # =================================================

            cv2.putText(
                frame,
                text,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # ========================================================
    # TITLE
    # ========================================================

    cv2.putText(
        frame,
        "MASK RECOGNITION SYSTEM",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Mask Recognition",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ============================================================
# CLOSE CAMERA
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("Camera closed.")