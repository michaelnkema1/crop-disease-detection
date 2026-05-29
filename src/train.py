"""
train.py — Two-phase training loop for the crop disease CNN.

Phase 1 (Epochs 1-3):  Frozen backbone, train classifier head only (fast convergence).
Phase 2 (Epochs 4-15): Unfreeze last 2 EfficientNet blocks + head, fine-tune end-to-end.

Run:
    cd crop-disease-detection
    python src/train.py
"""

import sys
import os
import time
import json

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # headless — save plots to files

# Allow running from either project root or src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PHASE1_EPOCHS, PHASE1_LR,
    PHASE2_EPOCHS, PHASE2_LR, PHASE2_LR_MIN,
    WEIGHT_DECAY,
    BEST_MODEL_PATH, LAST_MODEL_PATH,
    PLOT_DIR, CKPT_DIR,
    CLASS_NAMES,
)
from dataset import get_dataloaders
from model import CropDiseaseModel


# ─── Helpers ──────────────────────────────────────────────────────────────────

def format_time(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def run_epoch(
    model: CropDiseaseModel,
    loader,
    criterion: nn.Module,
    optimizer=None,
    device: torch.device = torch.device("cpu"),
    training: bool = True,
    desc: str = "",
) -> tuple[float, float]:
    """
    Runs one epoch of training or evaluation.
    Returns (avg_loss, accuracy_percent).
    """
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=desc, leave=False, ncols=90):
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss   = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def save_plots(history: dict, phase_boundary: int):
    """Save loss and accuracy curves to PLOT_DIR."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Crop Disease Detection — Training History", fontsize=14, fontweight="bold")

    for ax, metric, title in zip(
        axes,
        [("train_loss", "val_loss"), ("train_acc", "val_acc")],
        ["Loss", "Accuracy (%)"],
    ):
        ax.plot(epochs, history[metric[0]], label="Train", linewidth=2)
        ax.plot(epochs, history[metric[1]], label="Val",   linewidth=2, linestyle="--")
        ax.axvline(x=phase_boundary + 0.5, color="gray", linestyle=":", label="Phase 2 start")
        ax.set_xlabel("Epoch")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, "training_history.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[Plot] Training curves saved → {out_path}")


# ─── Main training routine ────────────────────────────────────────────────────

def train():
    device = torch.device("cpu")
    print(f"\n{'='*60}")
    print(f"  Crop Disease CNN — Training on {device}")
    print(f"  {PHASE1_EPOCHS} Phase-1 epochs + {PHASE2_EPOCHS} Phase-2 epochs")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("Loading datasets …")
    loaders = get_dataloaders()

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\nBuilding model …")
    model = CropDiseaseModel(pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc":  [], "val_acc":  [],
    }
    best_val_acc  = 0.0
    global_epoch  = 0

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1 — Train classifier head only
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print(f"  PHASE 1 — Classifier head training ({PHASE1_EPOCHS} epochs)")
    print(f"{'─'*60}")
    model.freeze_backbone()
    optimizer_p1 = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PHASE1_LR, weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(1, PHASE1_EPOCHS + 1):
        global_epoch += 1
        t0 = time.time()

        train_loss, train_acc = run_epoch(
            model, loaders["Train"], criterion, optimizer_p1,
            device=device, training=True,
            desc=f"[P1 E{epoch}/{PHASE1_EPOCHS}] Train",
        )
        val_loss, val_acc = run_epoch(
            model, loaders["Val"], criterion,
            device=device, training=False,
            desc=f"[P1 E{epoch}/{PHASE1_EPOCHS}] Val  ",
        )

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Phase1 [{epoch:2d}/{PHASE1_EPOCHS}]  "
            f"Train loss={train_loss:.4f} acc={train_acc:.2f}%  |  "
            f"Val loss={val_loss:.4f} acc={val_acc:.2f}%  "
            f"({format_time(elapsed)})"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save(BEST_MODEL_PATH)
            print(f"  ✓ New best val acc: {best_val_acc:.2f}%")

    phase1_boundary = global_epoch

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2 — Fine-tune last 2 backbone blocks + head
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print(f"  PHASE 2 — End-to-end fine-tuning ({PHASE2_EPOCHS} epochs)")
    print(f"{'─'*60}")
    model.unfreeze_last_blocks(num_blocks=2)
    optimizer_p2 = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PHASE2_LR, weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(
        optimizer_p2, T_max=PHASE2_EPOCHS, eta_min=PHASE2_LR_MIN
    )

    for epoch in range(1, PHASE2_EPOCHS + 1):
        global_epoch += 1
        t0 = time.time()

        train_loss, train_acc = run_epoch(
            model, loaders["Train"], criterion, optimizer_p2,
            device=device, training=True,
            desc=f"[P2 E{epoch}/{PHASE2_EPOCHS}] Train",
        )
        val_loss, val_acc = run_epoch(
            model, loaders["Val"], criterion,
            device=device, training=False,
            desc=f"[P2 E{epoch}/{PHASE2_EPOCHS}] Val  ",
        )
        scheduler.step()

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        lr_now = scheduler.get_last_lr()[0]
        print(
            f"Phase2 [{epoch:2d}/{PHASE2_EPOCHS}]  "
            f"Train loss={train_loss:.4f} acc={train_acc:.2f}%  |  "
            f"Val loss={val_loss:.4f} acc={val_acc:.2f}%  "
            f"lr={lr_now:.2e}  ({format_time(elapsed)})"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save(BEST_MODEL_PATH)
            print(f"  ✓ New best val acc: {best_val_acc:.2f}%")

    # Save last model regardless
    model.save(LAST_MODEL_PATH)

    # ── Summary ───────────────────────────────────────────────────────────────
    save_plots(history, phase1_boundary)

    # Save history to JSON for later inspection
    history_path = os.path.join(PLOT_DIR, "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val accuracy : {best_val_acc:.2f}%")
    print(f"  Best model saved  : {BEST_MODEL_PATH}")
    print(f"  Training curves   : {PLOT_DIR}/training_history.png")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    train()
