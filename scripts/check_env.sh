#!/bin/bash
# Quick health check for the CS336 A1/A5 environments.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

for proj in assignment1-basics assignment5-alignment; do
  echo "================ $proj ================"
  cd "$ROOT/$proj" || exit 1
  uv run python - <<'EOF'
import platform, sys
import torch
print(f"python {sys.version.split()[0]} ({platform.machine()})")
print(f"torch  {torch.__version__}  mps={torch.backends.mps.is_available()}  cuda={torch.cuda.is_available()}")
x = torch.randn(256, 256, device="mps" if torch.backends.mps.is_available() else "cpu")
print("matmul ok:", tuple((x @ x).shape))
EOF
  uv run pytest -q 2>&1 | tail -2
done

echo "================ data ================"
ls -lh "$ROOT/assignment1-basics/data" 2>/dev/null | tail -n +2
