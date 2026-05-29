"""
predict.py — Single-image inference CLI.

Usage:
    cd crop-disease-detection
    python src/predict.py --image path/to/leaf.jpg
    python src/predict.py --image path/to/leaf.jpg --top 5
"""

import sys
import os
import argparse

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CLASS_NAMES, BEST_MODEL_PATH,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
)
from model import CropDiseaseModel


# ─── Inference transform (same as Val/Test) ───────────────────────────────────
INFER_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def predict(image_path: str, top_k: int = 3, model_path: str = BEST_MODEL_PATH):
    """
    Run inference on a single image and print top-k predictions.

    Args:
        image_path: Path to the input leaf image.
        top_k:      Number of top predictions to show.
        model_path: Path to the saved model weights.

    Returns:
        List of (class_name, confidence_percent) tuples.
    """
    # ── Validate input ────────────────────────────────────────────────────────
    if not os.path.isfile(image_path):
        print(f"[ERROR] File not found: {image_path}")
        sys.exit(1)

    if not os.path.isfile(model_path):
        print(f"[ERROR] Model weights not found: {model_path}")
        print("  Run `python src/train.py` first.")
        sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────────────
    model = CropDiseaseModel.load(model_path)
    model.eval()

    # ── Preprocess image ──────────────────────────────────────────────────────
    image = Image.open(image_path).convert("RGB")
    tensor = INFER_TRANSFORM(image).unsqueeze(0)   # (1, 3, 224, 224)

    # ── Inference ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze(0)  # (29,)

    top_probs, top_indices = probs.topk(k=min(top_k, len(CLASS_NAMES)))

    # ── Format results ────────────────────────────────────────────────────────
    results = []
    print(f"\n{'─'*55}")
    print(f"  Image   : {os.path.basename(image_path)}")
    print(f"  Top-{top_k} Predictions:")
    print(f"{'─'*55}")

    for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), 1):
        class_name = CLASS_NAMES[idx]
        crop, disease = class_name.split("___")
        confidence = prob * 100

        results.append((class_name, confidence))

        bar_len = int(confidence / 100 * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)

        print(f"  {rank}. {crop} — {disease}")
        print(f"     [{bar}] {confidence:5.2f}%")
        if rank < top_k:
            print()

    print(f"{'─'*55}\n")
    return results


# ─── CLI ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Crop Disease Detection — Single Image Predictor"
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to the input leaf image (JPG/PNG)."
    )
    parser.add_argument(
        "--top", type=int, default=3,
        help="Number of top predictions to display (default: 3)."
    )
    parser.add_argument(
        "--model", default=BEST_MODEL_PATH,
        help=f"Path to model weights (default: {BEST_MODEL_PATH})."
    )
    args = parser.parse_args()
    predict(args.image, top_k=args.top, model_path=args.model)


if __name__ == "__main__":
    main()
