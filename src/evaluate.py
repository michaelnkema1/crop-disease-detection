"""
evaluate.py — Evaluate the best saved model on the held-out Test split.

Outputs:
  • Overall accuracy
  • Per-class precision, recall, F1 (sklearn classification report)
  • Confusion matrix heatmap → outputs/plots/confusion_matrix.png

Run:
    cd crop-disease-detection
    python src/evaluate.py
"""

import sys
import os

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import CLASS_NAMES, BEST_MODEL_PATH, PLOT_DIR
from dataset import get_dataloaders
from model import CropDiseaseModel


def evaluate():
    device = torch.device("cpu")
    print(f"\n{'='*60}")
    print(f"  Crop Disease CNN — Test Set Evaluation")
    print(f"  Model: {BEST_MODEL_PATH}")
    print(f"{'='*60}\n")

    # ── Load model ────────────────────────────────────────────────────────────
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"[ERROR] No checkpoint found at {BEST_MODEL_PATH}")
        print("  Run `python src/train.py` first.")
        return

    model = CropDiseaseModel.load(BEST_MODEL_PATH)
    model.to(device)
    model.eval()

    # ── Load test data ────────────────────────────────────────────────────────
    print("Loading test dataset …")
    loaders = get_dataloaders()
    test_loader = loaders["Test"]

    # ── Inference ─────────────────────────────────────────────────────────────
    all_preds, all_labels, all_probs = [], [], []

    print("Running inference …")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs  = F.softmax(logits, dim=1)
            preds  = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Overall accuracy ──────────────────────────────────────────────────────
    accuracy = 100.0 * (all_preds == all_labels).sum() / len(all_labels)
    print(f"\n  Overall Test Accuracy: {accuracy:.2f}%\n")

    # ── Per-class report ──────────────────────────────────────────────────────
    # Use short names for readability
    short_names = [c.replace("___", " — ") for c in CLASS_NAMES]
    report = classification_report(
        all_labels, all_preds,
        target_names=short_names,
        digits=3,
    )
    print("Per-class Classification Report:")
    print(report)

    # Save report to file
    report_path = os.path.join(PLOT_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Overall Test Accuracy: {accuracy:.2f}%\n\n")
        f.write(report)
    print(f"[Report] Saved → {report_path}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # row-normalize

    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(
        cm_norm,
        ax=ax,
        annot=True, fmt=".2f",
        cmap="Blues",
        xticklabels=short_names,
        yticklabels=short_names,
        linewidths=0.4,
        vmin=0, vmax=1,
        annot_kws={"size": 7},
    )
    ax.set_title("Normalised Confusion Matrix — Test Set", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()

    cm_path = os.path.join(PLOT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[Plot] Confusion matrix saved → {cm_path}")

    # ── Top misclassified pairs ───────────────────────────────────────────────
    print("\nTop-10 most confused class pairs:")
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    flat_idx = np.argsort(cm_no_diag.ravel())[::-1][:10]
    for rank, fi in enumerate(flat_idx, 1):
        true_cls = CLASS_NAMES[fi // len(CLASS_NAMES)]
        pred_cls = CLASS_NAMES[fi %  len(CLASS_NAMES)]
        count    = cm_no_diag.ravel()[fi]
        print(f"  {rank:2d}. {true_cls!r:40s} → {pred_cls!r:40s}  ({count} samples)")

    print(f"\n{'='*60}")
    print(f"  Evaluation complete!")
    print(f"  Test accuracy: {accuracy:.2f}%")
    print(f"  Outputs in:    {PLOT_DIR}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    evaluate()
