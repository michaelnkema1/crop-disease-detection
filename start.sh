#!/usr/bin/env bash
# start.sh — Launch the CropScan AI web server
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Activate virtual environment
if [ ! -d ".venv" ]; then
  echo "❌  Virtual environment not found. Run: python3 -m venv .venv && pip install -r requirements.txt"
  exit 1
fi
source .venv/bin/activate

echo ""
echo "🌿  CropScan AI — Starting server..."
echo "    Model:  outputs/checkpoints/best_model.pth"
echo "    URL:    http://localhost:8000"
echo ""

cd api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
