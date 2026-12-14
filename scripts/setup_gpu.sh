#!/bin/bash
# One-shot environment setup for a Linux GPU box (e.g. B200).
# Syncs both assignment environments and verifies CUDA is visible to torch.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found; run this on the GPU machine." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "CUDA runtime reported by driver: $(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -1)"

if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

echo
echo "=============== A1 (assignment1-basics) ==============="
cd "$ROOT/assignment1-basics"
uv sync
uv run python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
    x = torch.randn(1024, 1024, device="cuda")
    print("matmul ok:", tuple((x @ x).shape))
PY

echo
echo "=============== A5 (assignment5-alignment) ==============="
cd "$ROOT/assignment5-alignment"
uv sync --extra gpu --no-install-package flash-attn
uv sync --extra gpu
uv run python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| capability:", torch.cuda.get_device_capability(0))
PY

echo
echo "Environments ready. A1 corpora are NOT in git; put them under assignment1-basics/data/"
echo "(see scripts/download_a1_data.sh). A5 data is already in the repo."
