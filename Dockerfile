# ── HuggingFace Spaces — CropScan AI ─────────────────────────────────────────
# Base: slim Python 3.12 (CPU-only torch saves ~1.5 GB of image weight)
FROM python:3.12-slim

# ── System deps ───────────────────────────────────────────────────────────────
# gcc     — needed to compile some pip packages
# libgomp1 — OpenMP shared library required by torch CPU kernels
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python deps ───────────────────────────────────────────────────────
# Step 1: CPU-only PyTorch from the dedicated whl index (avoids 1.5 GB CUDA wheels)
RUN pip install --no-cache-dir \
        torch \
        torchvision \
        --index-url https://download.pytorch.org/whl/cpu

# Step 2: All other dependencies from PyPI
RUN pip install --no-cache-dir \
        "timm>=0.9.0" \
        "scikit-learn>=1.3.0" \
        "Pillow>=9.5.0" \
        "numpy>=1.24.0" \
        "tqdm>=4.65.0" \
        "fastapi>=0.100.0" \
        "uvicorn[standard]>=0.23.0" \
        "python-multipart>=0.0.6"

# ── Copy application files ────────────────────────────────────────────────────
# Only what the server needs — no dataset, no venv, no training artifacts
COPY src/   ./src/
COPY api/   ./api/
COPY outputs/checkpoints/best_model.pth ./outputs/checkpoints/best_model.pth

# ── Environment ───────────────────────────────────────────────────────────────
# PYTHONPATH — /app lets predictor.py import from src/*
#              /app/api lets main.py resolve `from predictor import ...`
# PYTHONUNBUFFERED — real-time logs in the HF Spaces log viewer
ENV PYTHONPATH=/app:/app/api \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# ── HuggingFace Spaces requires a non-root user (UID 1000) ───────────────────
RUN useradd -m -u 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

# ── Port (HF Spaces routes external traffic to 7860) ─────────────────────────
EXPOSE 7860

# ── Launch ────────────────────────────────────────────────────────────────────
# cd into api/ so relative imports in main.py (e.g. `from predictor import`)
# resolve without changing any source files.
CMD ["sh", "-c", "cd /app/api && uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
