"""Fetch the Robocall Audio Dataset (metadata, FTC letters and the audio referenced by
metadata.csv) from GitHub with parallel HTTP requests.

Equivalent to ``git clone https://github.com/wspr-ncsu/robocall-audio-dataset data/raw``
but much faster on slow links, and it skips the ``_right.wav`` channels that are not
transcribed and not used here. Files that already exist are not downloaded again.
"""
from __future__ import annotations

import csv
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://raw.githubusercontent.com/wspr-ncsu/robocall-audio-dataset/{rev}/"


def _get(url: str, dest: Path, retries: int = 4) -> tuple[str, bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest), True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    err = ""
    for _ in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            tmp.replace(dest)
            return str(dest), True, "ok"
        except Exception as e:  # network hiccup: retry
            err = f"{type(e).__name__}: {e}"
    return str(dest), False, err


DATASET_COMMIT = "5aa6f3bfa8563ce8c1c75ebf8a2271e6ff6b4272"  # main as of 2024-07-25


def download(out_dir: Path, rev: str = DATASET_COMMIT, workers: int = 16) -> dict:
    base = BASE.format(rev=rev)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.csv", "README.md"):
        _get(base + name, out_dir / name)
    with open(out_dir / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rel = sorted({r["file_name"] for r in rows} | {r["case_pdf"] for r in rows})
    jobs = [(base + urllib.parse.quote(p), out_dir / p) for p in rel]
    ok, failed = 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_get, u, d) for u, d in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            path, success, msg = fu.result()
            ok += success
            if not success:
                failed.append((path, msg))
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} files", flush=True)
    return {"requested": len(jobs), "ok": ok, "failed": failed}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    res = download(out)
    print(f"downloaded {res['ok']}/{res['requested']}; failed: {len(res['failed'])}")
    for p, m in res["failed"]:
        print("  FAILED", p, m)
