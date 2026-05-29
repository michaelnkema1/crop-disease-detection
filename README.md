---
title: CropScan AI
emoji: 🌿
colorFrom: green
colorTo: emerald
sdk: docker
app_port: 7860
short_description: Detect 29 crop diseases from leaf photos using EfficientNet-B0 (99.56% accuracy)
tags:
  - agriculture
  - computer-vision
  - image-classification
  - pytorch
  - efficientnet
pinned: false
---

# Crop Disease Detection 🌿

A CNN-based image classifier that detects **29 crop diseases** across 9 plant types using transfer learning with **EfficientNet-B0**.

> **Test Accuracy: 99.56%** · Macro F1: 0.995 · 29 classes · 67,000+ images

## Results

| Metric | Score |
|--------|-------|
| Test Accuracy | **99.56%** |
| Macro Avg Precision | 99.6% |
| Macro Avg Recall | 99.5% |
| Macro Avg F1 | 99.5% |
| Model size | ~19 MB |

25 out of 29 classes achieved a **perfect F1 score of 1.000**. The only misclassifications (6 total out of 1,354 test images) were between visually similar Corn leaf diseases.

## Supported Crops & Diseases

| Crop | Conditions |
|------|-----------|
| Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| Bell Pepper | Bacterial Spot, Healthy |
| Cherry | Powdery Mildew, Healthy |
| Corn (Maize) | Cercospora Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| Grape | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| Peach | Bacterial Spot, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Strawberry | Leaf Scorch, Healthy |
| Tomato | Bacterial Spot, Early Blight, Late Blight, Septoria Leaf Spot, Yellow Leaf Curl Virus, Healthy |

## Project Structure

```
crop-disease-detection/
├── dataset/               ← Your dataset (Train/Val/Test splits)
├── src/
│   ├── config.py          ← Hyperparameters & paths
│   ├── dataset.py         ← Dataset class & DataLoaders
│   ├── model.py           ← EfficientNet-B0 transfer learning model
│   ├── train.py           ← Two-phase training loop
│   ├── evaluate.py        ← Test set evaluation & confusion matrix
│   └── predict.py         ← Single-image inference CLI
├── outputs/
│   ├── checkpoints/       ← best_model.pth, last_model.pth
│   └── plots/             ← training curves, confusion matrix
├── requirements.txt
└── README.md
```

## Setup

> **Note**: The `dataset/` folder is **not included** in this repository (too large). 
> Place your dataset in `dataset/` following the structure below:
> ```
> dataset/{Crop}/Train|Val|Test/{Disease}/*.jpg
> ```
> This project uses the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) as a base.

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt  # CPU-only torch ~250 MB
```

> **Note**: The `requirements.txt` uses `--index-url https://download.pytorch.org/whl/cpu`
> to install the CPU-only PyTorch build (saves ~1.5 GB vs the default CUDA build).

### 2. Train the Model

```bash
source .venv/bin/activate
cd crop-disease-detection
python src/train.py
```

Training runs in two phases:
- **Phase 1** (3 epochs): Trains only the classifier head — fast convergence.
- **Phase 2** (12 epochs): Fine-tunes the last 2 EfficientNet blocks + head with cosine LR decay.

Progress bars and loss/accuracy stats are printed per epoch. The best model (by validation accuracy) is auto-saved to `outputs/checkpoints/best_model.pth`.

### 3. Evaluate on Test Set

```bash
python src/evaluate.py
```

Outputs:
- Overall test accuracy
- Per-class precision, recall, F1-score
- Normalised confusion matrix → `outputs/plots/confusion_matrix.png`
- Top-10 most confused class pairs

### 4. Predict on a Single Image

```bash
python src/predict.py --image path/to/leaf.jpg
python src/predict.py --image path/to/leaf.jpg --top 5
```

Example output:
```
───────────────────────────────────────────────────────
  Image   : leaf.jpg
  Top-3 Predictions:
───────────────────────────────────────────────────────
  1. Tomato — Early Blight
     [████████████████████░░░░░░░░░░] 67.43%

  2. Tomato — Septoria Leaf Spot
     [████████░░░░░░░░░░░░░░░░░░░░░░] 25.11%

  3. Tomato — Late Blight
     [██░░░░░░░░░░░░░░░░░░░░░░░░░░░░]  7.46%
───────────────────────────────────────────────────────
```

## Model Architecture

```
Input (224×224×3)
      ↓
EfficientNet-B0 backbone (pretrained on ImageNet)
      ↓
Global Average Pooling → 1280-dim feature vector
      ↓
Dropout(0.4) → Linear(1280→512) → BatchNorm → ReLU
      ↓
Dropout(0.3) → Linear(512→29)
      ↓
Softmax → Predicted disease class
```

## Expected Performance

| Metric | Value |
|--------|-------|
| Validation accuracy | ~90–94% (CPU, 15 epochs) |
| Training time | ~12–20 hrs on CPU |
| Model size | ~21 MB |

## Adjusting Hyperparameters

All hyperparameters live in `src/config.py`. Key settings:

```python
BATCH_SIZE    = 16     # Increase if you have more RAM
PHASE1_EPOCHS = 3      # Head-only training
PHASE2_EPOCHS = 12     # Fine-tuning epochs
PHASE1_LR     = 1e-3
PHASE2_LR     = 1e-4
```
