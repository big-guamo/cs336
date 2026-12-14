#!/bin/bash
# Download + verify the CS336 A1 OpenWebText sample (hf-mirror), then gunzip.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/assignment1-basics/data" || exit 1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
DL="$ROOT/scripts/hf_parallel_dl.py"
HF="${HF_ENDPOINT:-https://hf-mirror.com}"
BASE="$HF/datasets/stanford-cs336/owt-sample/resolve/main"

fetch_verify() { # file expected_sha256
  local f="$1" want="$2"
  for attempt in 1 2 3; do
    python3 "$DL" "$BASE/$f" "$f" --threads 8
    local got
    got=$(shasum -a 256 "$f" | awk '{print $1}')
    if [ "$got" = "$want" ]; then
      echo "VERIFIED $f"
      return 0
    fi
    echo "HASH MISMATCH $f (attempt $attempt): $got != $want"
    sleep 2
  done
  return 1
}

fetch_verify owt_valid.txt.gz bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80 || exit 1
gunzip -f owt_valid.txt.gz && echo "OK owt_valid.txt $(stat -f%z owt_valid.txt)"

fetch_verify owt_train.txt.gz b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf || exit 1
gunzip -f owt_train.txt.gz && echo "OK owt_train.txt $(stat -f%z owt_train.txt)"

echo "ALL DONE"
