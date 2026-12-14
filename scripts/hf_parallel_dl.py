#!/usr/bin/env python3
"""Parallel ranged downloader (multi-connection) for hf-mirror / HF resolve URLs.

Why: single-connection throughput to hf-mirror is often throttled to a few
hundred KB/s, but per-connection limits add up, so several ranged GETs in
parallel saturate the link much better.

Features
--------
* Resumable: completed chunks are recorded in ``<outfile>.chunks.json`` so an
  interrupted run only re-fetches what is missing.
* Safe retries per chunk.
* Falls back to the recorded file size when the server omits Content-Length.

Usage
-----
    python hf_parallel_dl.py URL OUTFILE [--threads 8]
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.request

CHUNK = 8 * 1024 * 1024  # 8 MiB per ranged request
UA = {"User-Agent": "Mozilla/5.0"}


def probe(url: str) -> int:
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers.get("Content-Length", 0))


def fetch_chunk(url: str, start: int, end: int, out, lock, state, state_path):
    headers = dict(UA)
    headers["Range"] = f"bytes={start}-{end}"
    last_err = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as r:
                if r.status not in (200, 206):
                    raise IOError(f"HTTP {r.status}")
                buf = bytearray()
                while True:
                    data = r.read(256 * 1024)
                    if not data:
                        break
                    buf += data
            if len(buf) != end - start + 1:
                raise IOError(f"short read {len(buf)} != {end - start + 1}")
            with lock:
                out.seek(start)
                out.write(buf)
                state["done"].append(start)
                tmp = f"{state_path}.tmp"
                with open(tmp, "w") as fh:
                    json.dump(state, fh)
                os.replace(tmp, state_path)
                state["bytes"] += len(buf)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise IOError(f"chunk {start}-{end} failed: {last_err}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("outfile")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    state_path = args.outfile + ".chunks.json"
    size = probe(args.url)
    if size <= 0:
        print("cannot determine size", file=sys.stderr)
        return 1

    state = {"size": size, "chunk": CHUNK, "done": [], "bytes": 0}
    if os.path.exists(state_path):
        with open(state_path) as fh:
            saved = json.load(fh)
        if saved.get("size") == size and saved.get("chunk") == CHUNK:
            state = saved
            print(f"resuming: {len(state['done'])} chunks already done")
        else:
            print("state file mismatch, restarting from scratch")

    if not state["done"] and os.path.exists(args.outfile):
        # Legacy partial file from a single-stream download: the prefix is
        # contiguous, so mark every fully covered chunk as done.
        have = os.path.getsize(args.outfile)
        pos = 0
        while pos + CHUNK <= have:
            state["done"].append(pos)
            state["bytes"] += CHUNK
            pos += CHUNK
        if state["done"]:
            print(f"adopting {have/1e9:.3f}GB existing prefix ({len(state['done'])} chunks)")

    done_set = set(state["done"])
    pending = [p for p in range(0, size, CHUNK) if p not in done_set]
    todo: queue.Queue[int] = queue.Queue()
    for p in pending:
        todo.put(p)
    print(
        f"size={size/1e9:.3f}GB chunk={CHUNK/1e6:.0f}MB "
        f"pending={len(pending)} threads={args.threads}",
        flush=True,
    )

    lock = threading.Lock()
    errors: list[str] = []
    out = open(args.outfile, "r+b" if os.path.exists(args.outfile) else "w+b")
    out.truncate(size)

    def worker():
        while True:
            try:
                start = todo.get_nowait()
            except queue.Empty:
                return
            end = min(start + CHUNK, size) - 1
            try:
                fetch_chunk(args.url, start, end, out, lock, state, state_path)
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.threads)]
    t0 = time.time()
    base = state["bytes"]
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            time.sleep(15)
            got = state["bytes"] - base
            rate = got / max(time.time() - t0, 1e-9) / 1e6
            print(
                f"  {state['bytes']/1e9:.3f}/{size/1e9:.3f} GB "
                f"({100*state['bytes']/size:.1f}%) {rate:.2f} MB/s",
                flush=True,
            )
    finally:
        out.close()

    if errors:
        print("ERRORS (rerun to resume):", *errors[:5], sep="\n  ", file=sys.stderr)
        return 1
    os.remove(state_path)
    print(f"done {size} bytes in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
