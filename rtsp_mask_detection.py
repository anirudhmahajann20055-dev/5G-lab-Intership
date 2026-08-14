import cv2
from ultralytics import YOLO
import time

# ============================================================
# MASK RECOGNITION - RTSP CAMERA
# ============================================================

# ============================================================
# MODEL PATH
# ============================================================

MODEL_PATH = r"C:\Users\Aniru\OneDrive\Desktop\mask recognition\runs\detect\train-2\weights\best.pt"

# ============================================================
# RTSP STREAM
# ============================================================

RTSP_URL = "rtsp://192.168.30.23:8554/primary1"

# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")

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
# CONNECT TO RTSP
# ============================================================

print("Connecting to RTSP stream...")
print(RTSP_URL)

cap = cv2.VideoCapture(
    RTSP_URL,
    cv2.CAP_FFMPEG
)

# Reduce buffering
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():

    print("ERROR: Could not open RTSP stream.")
    print("Check that the RTSP camera is running.")

    input("Press Enter to close...")
    exit()

print("RTSP camera connected.")
print("Press Q to close.")

# ============================================================
# CAMERA RESOLUTION
# ============================================================

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    # ========================================================
    # CHECK FRAME
    # ========================================================

    if not ret:

        print("ERROR: Could not read RTSP frame.")

        break

    # ========================================================
    # RUN YOLO DETECTION
    # ========================================================

    results = model(
        frame,
        conf=0.40,
        verbose=False
    )

    result = results[0]

    # ========================================================
    # PROCESS DETECTIONS
    # ========================================================

    if result.boxes is not None:

        for box in result.boxes:

            # ------------------------------------------------
            # COORDINATES
            # ------------------------------------------------

            x1, y1, x2, y2 = (
                box.xyxy[0]
                .cpu()
                .numpy()
                .astype(int)
            )

            # ------------------------------------------------
            # CONFIDENCE
            # ------------------------------------------------

            confidence = float(box.conf[0])

            # ------------------------------------------------
            # CLASS ID
            # ------------------------------------------------

            class_id = int(box.cls[0])

            # ------------------------------------------------
            # LABEL
            # ------------------------------------------------

            label = DISPLAY_CLASSES.get(
                class_id,
                "unknown"
            )

            text = f"{label} {confidence * 100:.1f}%"

            # =================================================
            # COLORS
            # =================================================

            if class_id == 0:

                # MASK DETECTED
                color = (0, 255, 0)

            elif class_id == 2:

                # MASK NOT DETECTED
                color = (0, 0, 255)

            else:

                # FACE NOT DETECTED
                color = (0, 255, 255)

            # =================================================
            # BOUNDING BOX
            # =================================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # =================================================
            # LABEL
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
    # RTSP STATUS
    # ========================================================

    cv2.putText(
        frame,
        "RTSP: CONNECTED",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # ========================================================
    # SHOW WINDOW
    # ========================================================

    cv2.imshow(
        "Mask Recognition - RTSP Camera",
        frame
    )

    # ========================================================
    # PRESS Q TO EXIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break

# ============================================================
# CLOSE
# ============================================================

cap.release()

cv2.destroyAllWindows()

print("RTSP camera closed.")