#!/bin/bash
# Download CS336 A1 datasets (TinyStories + OpenWebText sample) via hf-mirror.
set -u
cd "$(dirname "$0")/../assignment1-basics/data" || exit 1
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
# HF_ENDPOINT: https://huggingface.co on a normal network, https://hf-mirror.com in China
M="${HF_ENDPOINT:-https://hf-mirror.com}/datasets"
dl() { # url outfile
  local url="$1" out="$2" i
  for i in $(seq 1 30); do
    curl -sL --retry 2 --retry-all-errors -C - --connect-timeout 20 -m 1800 -o "$out" "$url" && return 0
    echo "  retry $i for $out ($(stat -f%z "$out" 2>/dev/null) bytes)"
    sleep 3
  done
  return 1
}
dl "$M/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt" TinyStoriesV2-GPT4-train.txt && echo "OK TinyStories train"
dl "$M/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt" TinyStoriesV2-GPT4-valid.txt && echo "OK TinyStories valid"
dl "$M/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz" owt_valid.txt.gz && gunzip -f owt_valid.txt.gz && echo "OK owt valid"
dl "$M/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz" owt_train.txt.gz && gunzip -f owt_train.txt.gz && echo "OK owt train"
echo "ALL DONE"
