"""
config.py — Central configuration for all hyperparameters, paths, and class labels.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
CKPT_DIR    = os.path.join(OUTPUT_DIR, "checkpoints")
PLOT_DIR    = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
# The dataset structure is: dataset/{Crop}/{Split}/{Disease}/image.JPG
# We flatten Crop + Disease into a single label: "Crop___Disease"
SPLITS = ["Train", "Val", "Test"]

# ─── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "efficientnet_b0"   # Lightweight, CPU-friendly backbone
IMAGE_SIZE   = 224                 # EfficientNet-B0 default input size
NUM_CLASSES  = 29

# ─── Training (CPU-optimised) ─────────────────────────────────────────────────
BATCH_SIZE         = 16           # Smaller batch for CPU memory
NUM_WORKERS        = 4            # Parallel data loading threads
PIN_MEMORY         = False        # Only beneficial with GPU

# Phase 1 — Frozen backbone, train classifier head only
PHASE1_EPOCHS      = 3
PHASE1_LR          = 1e-3

# Phase 2 — Unfreeze last 2 blocks, fine-tune end-to-end
PHASE2_EPOCHS      = 12
PHASE2_LR          = 1e-4
PHASE2_LR_MIN      = 1e-6         # Cosine annealing floor

# Regularisation
WEIGHT_DECAY       = 1e-4
DROPOUT_RATE       = 0.4

# ─── Checkpointing ────────────────────────────────────────────────────────────
BEST_MODEL_PATH    = os.path.join(CKPT_DIR, "best_model.pth")
LAST_MODEL_PATH    = os.path.join(CKPT_DIR, "last_model.pth")

# ─── ImageNet normalisation (used by EfficientNet pretrained weights) ─────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─── All 29 class labels (Crop___Disease) ────────────────────────────────────
CLASS_NAMES = [
    "Apple___Apple Scab",
    "Apple___Black Rot",
    "Apple___Cedar Apple Rust",
    "Apple___Healthy",
    "Bell Pepper___Bacterial Spot",
    "Bell Pepper___Healthy",
    "Cherry___Healthy",
    "Cherry___Powdery Mildew",
    "Corn (Maize)___Cercospora Leaf Spot",
    "Corn (Maize)___Common Rust",
    "Corn (Maize)___Healthy",
    "Corn (Maize)___Northern Leaf Blight",
    "Grape___Black Rot",
    "Grape___Esca (Black Measles)",
    "Grape___Healthy",
    "Grape___Leaf Blight",
    "Peach___Bacterial Spot",
    "Peach___Healthy",
    "Potato___Early Blight",
    "Potato___Healthy",
    "Potato___Late Blight",
    "Strawberry___Healthy",
    "Strawberry___Leaf Scorch",
    "Tomato___Bacterial Spot",
    "Tomato___Early Blight",
    "Tomato___Healthy",
    "Tomato___Late Blight",
    "Tomato___Septoria Leaf Spot",
    "Tomato___Yellow Leaf Curl Virus",
]

assert len(CLASS_NAMES) == NUM_CLASSES, \
    f"CLASS_NAMES count ({len(CLASS_NAMES)}) must equal NUM_CLASSES ({NUM_CLASSES})"
