#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${1:-artifacts/demo_run}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"

echo "=== [1/4] Generating calibrated 3-view synthetic scenes ==="
PYTHONPATH=src:scripts "$PYTHON_BIN" scripts/generate_synthetic_scenes.py \
  --output-dir "$WORK_DIR/scenes" \
  --num-scenes 12

echo "=== [2/4] Running multi-view consensus & 3D spatial verification ==="
PYTHONPATH=src "$PYTHON_BIN" -m mv_verifier.cli run \
  --input-dir "$WORK_DIR/scenes" \
  --output-dir "$WORK_DIR/pipeline_out" \
  --rig synthetic_rig \
  --backend lightweight \
  --render-viz

echo "=== [3/4] Running scene-grouped PyTorch fine-tuning ==="
PYTHONPATH=src "$PYTHON_BIN" -m mv_verifier.cli train \
  --input-dir "$WORK_DIR/scenes" \
  --output-dir "$WORK_DIR/train_out" \
  --auto-approved "$WORK_DIR/pipeline_out/auto_approved.jsonl" \
  --epochs 4 \
  --batch-size 4 \
  --eval-robustness

echo "=== [4/4] Exporting TorchScript model & running parity check ==="
PYTHONPATH=src "$PYTHON_BIN" -m mv_verifier.cli export-torchscript \
  --checkpoint "$WORK_DIR/train_out/best_detector.pt" \
  --output "$WORK_DIR/train_out/best_detector_scripted.pt"

echo "Done! Inspect $WORK_DIR/pipeline_out/report.html"
