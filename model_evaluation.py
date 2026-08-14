from ultralytics import YOLO
import os

# ============================================================
# YOLO MODEL EVALUATION
# ============================================================

MODEL_PATH = r"C:\Users\Aniru\OneDrive\Desktop\mask recognition\runs\detect\train-2\weights\best.pt"

# IMPORTANT:
# Change this to the location of your dataset YAML file.
DATA_YAML = r"C:\Users\Aniru\OneDrive\Desktop\mask recognition\data.yaml"

print("=" * 60)
print("       YOLO MASK RECOGNITION MODEL EVALUATION")
print("=" * 60)

# Check model
if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model file not found:")
    print(MODEL_PATH)
    exit()

# Check data.yaml
if not os.path.exists(DATA_YAML):
    print("\nERROR: data.yaml not found:")
    print(DATA_YAML)
    print("\nPlease change DATA_YAML to your actual data.yaml path.")
    exit()

# ------------------------------------------------------------
# Load model
# ------------------------------------------------------------

print("\nLoading trained model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")
print("\nClasses:")
print(model.names)

# ------------------------------------------------------------
# Validate model
# ------------------------------------------------------------

print("\nStarting validation...")
print("Please wait...\n")

results = model.val(
    data=DATA_YAML,
    imgsz=640,
    batch=16,
    conf=0.001,
    iou=0.6,
    device="cpu",
    verbose=True
)

# ------------------------------------------------------------
# Get metrics
# ------------------------------------------------------------

precision = results.box.mp
recall = results.box.mr
map50 = results.box.map50
map5095 = results.box.map

# F1 score
if precision + recall > 0:
    f1 = 2 * (precision * recall) / (precision + recall)
else:
    f1 = 0

# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------

print("\n")
print("=" * 60)
print("              FINAL MODEL RESULTS")
print("=" * 60)

print(f"\nPrecision       : {precision * 100:.2f}%")
print(f"Recall          : {recall * 100:.2f}%")
print(f"F1-Score        : {f1 * 100:.2f}%")
print(f"mAP@50          : {map50 * 100:.2f}%")
print(f"mAP@50-95       : {map5095 * 100:.2f}%")

print("\n")
print("=" * 60)
print("              PER-CLASS RESULTS")
print("=" * 60)

# Per-class metrics
try:

    class_names = model.names

    for i, name in class_names.items():

        print(f"\nClass: {name}")

        print(
            f"Precision : "
            f"{results.box.p[i] * 100:.2f}%"
        )

        print(
            f"Recall    : "
            f"{results.box.r[i] * 100:.2f}%"
        )

        print(
            f"AP@50     : "
            f"{results.box.ap50[i] * 100:.2f}%"
        )

        print(
            f"AP@50-95  : "
            f"{results.box.ap[i] * 100:.2f}%"
        )

except Exception as e:

    print("\nPer-class metrics could not be displayed.")
    print(e)

print("\n")
print("=" * 60)
print("Evaluation completed successfully.")
print("=" * 60)

print("\nYOLO automatically saved detailed results in:")
print("runs/detect/val/")