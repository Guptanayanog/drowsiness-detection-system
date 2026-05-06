"""
config.py — Central settings for Drowsiness Detection System
"""

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_DIR        = "data/raw"
TRAIN_DIR          = "data/train"
VAL_DIR            = "data/val"
TEST_DIR           = "data/test"

DROWSY_MODEL_PATH  = "models/drowsiness_model.h5"
AGE_MODEL_PATH     = "models/age_model.h5"
HISTORY_PATH       = "models/training_history.npy"

# ── Haar Cascades (built into OpenCV — no download needed) ────────────────────
import cv2
FACE_CASCADE_PATH  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
EYE_CASCADE_PATH   = cv2.data.haarcascades + "haarcascade_eye.xml"

# ── Drowsiness Model ──────────────────────────────────────────────────────────
EYE_IMG_SIZE   = (24, 24)      # eye crop size for drowsiness CNN
FACE_IMG_SIZE  = (128, 128)    # face crop size for age CNN
BATCH_SIZE     = 64
EPOCHS         = 30
LEARNING_RATE  = 0.001

# ── Detection ─────────────────────────────────────────────────────────────────
EYE_CONF_THRESH    = 0.6       # confidence to classify as closed (sleeping)
FACE_SCALE         = 1.1
FACE_NEIGHBORS     = 5
EYE_SCALE          = 1.1
EYE_NEIGHBORS      = 3

# ── Age Groups (for UTKFace dataset) ─────────────────────────────────────────
AGE_BINS     = [0, 12, 18, 25, 35, 50, 65, 200]
AGE_LABELS   = ["Child(0-12)", "Teen(13-18)", "Young(19-25)",
                "Adult(26-35)", "Middle(36-50)", "Senior(51-65)", "Elder(65+)"]
NUM_AGE_CLASSES = len(AGE_LABELS)

# ── Classes ───────────────────────────────────────────────────────────────────
EYE_CLASSES    = ["Closed", "Open"]   # 0=Closed(drowsy), 1=Open(awake)

# ── Colors (BGR for OpenCV) ───────────────────────────────────────────────────
COLOR_SLEEPING = (0,   0,   220)    # Red   — sleeping person
COLOR_AWAKE    = (0,   200,  0)     # Green — awake person
COLOR_TEXT     = (255, 255, 255)    # White text

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR     = "output"
