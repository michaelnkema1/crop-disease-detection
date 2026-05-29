"""
predictor.py — Singleton model loader and inference helper for the FastAPI app.
"""

import io
import sys
import os
from typing import List, Dict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from config import CLASS_NAMES, BEST_MODEL_PATH, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from model import CropDiseaseModel

# ── Inference transform ───────────────────────────────────────────────────────
_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ── Severity map ──────────────────────────────────────────────────────────────
_HEALTHY_KEYWORD = "healthy"

# ── Singleton model ───────────────────────────────────────────────────────────
_model: CropDiseaseModel | None = None


def load_model() -> CropDiseaseModel:
    """Load model once and cache it globally."""
    global _model
    if _model is None:
        print(f"[Predictor] Loading model from {BEST_MODEL_PATH} …")
        _model = CropDiseaseModel.load(BEST_MODEL_PATH)
        _model.eval()
        print("[Predictor] Model ready.")
    return _model


def predict_image(image_bytes: bytes, top_k: int = 3) -> Dict:
    """
    Run inference on raw image bytes.

    Returns a dict with:
      - predictions: list of top-k results
      - top: the single best prediction
    """
    model = load_model()

    # Decode image
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _TRANSFORM(image).unsqueeze(0)   # (1, 3, 224, 224)

    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze(0)   # (29,)

    top_probs, top_indices = probs.topk(k=min(top_k, len(CLASS_NAMES)))

    predictions: List[Dict] = []
    for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), 1):
        label      = CLASS_NAMES[idx]
        crop, disease = label.split("___", 1)
        is_healthy = _HEALTHY_KEYWORD in disease.lower()
        predictions.append({
            "rank":       rank,
            "label":      label,
            "crop":       crop,
            "disease":    disease,
            "confidence": round(prob * 100, 2),
            "healthy":    is_healthy,
        })

    return {
        "predictions": predictions,
        "top":         predictions[0],
    }
