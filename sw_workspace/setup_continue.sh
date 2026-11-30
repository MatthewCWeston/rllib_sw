#!/usr/bin/env bash
# Seamless bootstrap script to resume training/evaluation from neon_branch on a fresh or existing VM.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$REPO_ROOT/sw_workspace"

echo "[1/3] Installing lightweight Python dependencies (preserving pre-installed JAX/Flax/Optax/Torch/TPU)..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --system --no-deps gymnasium==1.4.0 tabulate==0.10.0 onnx==1.23.2 onnxruntime==1.32.0 pygame==2.6.1 || \
  uv pip install --system gymnasium==1.4.0 tabulate==0.10.0 onnx==1.23.2 onnxruntime==1.32.0 pygame==2.6.1
else
  pip install -q gymnasium==1.4.0 tabulate==0.10.0 onnx==1.23.2 onnxruntime==1.32.0 pygame==2.6.1
fi

echo "[2/3] Ensuring /content/sw_workspace links to $WS_DIR..."
if [ ! -e /content/sw_workspace ]; then
  ln -s "$WS_DIR" /content/sw_workspace
  echo "  Symlinked /content/sw_workspace -> $WS_DIR"
else
  echo "  /content/sw_workspace already exists (leaving intact)."
fi

echo "[3/3] Verifying monitoring & ablation status..."
python3 /content/sw_workspace/monitor/usage_monitor.py --status
python3 /content/sw_workspace/eval/compare_ablations.py
echo "Bootstrap complete! See $WS_DIR/CONTINUATION.md for exact resume commands."
