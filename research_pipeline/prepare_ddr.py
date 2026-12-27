"""Resume/download full gradable DDR dataset (ctmedtech/DDR-dataset) at max-512px JPEGs for 5-cohort training."""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import time

import httpx
import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "ddr_data"
IMG_DIR = OUT_DIR / "images"
CSV_PATH = OUT_DIR / "labels.csv"
UNGRAD_CSV = OUT_DIR / "ungradable.csv"
HF_BASE = "https://huggingface.co/datasets/ctmedtech/DDR-dataset/resolve/main/DR_grading"

_tls = threading.local()


def get_client() -> httpx.Client:
    if not hasattr(_tls, "client"):
        _tls.client = httpx.Client(
            timeout=25.0,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=12),
            headers={"User-Agent": "Mozilla/5.0"},
        )
    return _tls.client


def fetch_one(task: tuple[str, str, int]) -> dict | None:
    split, fname, label = task
    out_path = IMG_DIR / f"{split}_{fname}"
    if not (out_path.exists() and out_path.stat().st_size > 1000):
        url = f"{HF_BASE}/{split}/{fname}"
        client = get_client()
        for attempt in range(5):
            try:
                resp = client.get(url)
                resp.raise_for_status()
                im = Image.open(io.BytesIO(resp.content)).convert("RGB")
                w, h = im.size
                scale = min(1.0, 512.0 / max(w, h))
                if scale < 1.0:
                    im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
                tmp_path = out_path.with_suffix(".tmp.jpg")
                im.save(tmp_path, format="JPEG", quality=92)
                tmp_path.replace(out_path)
                break
            except Exception as exc:
                if attempt == 4:
                    print(f"[WARN] Failed {split}/{fname}: {exc}", flush=True)
                    return None
                time.sleep(0.5 * (attempt + 1))
    return {
        "id": f"ddr_{split}_{Path(fname).stem}",
        "split": "val" if split == "valid" else split,
        "diagnosis": int(label),
        "img_path": str(out_path),
    }


def main():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        if len(df) >= 12400 and Path(df["img_path"].iloc[0]).exists():
            print(f"DDR already prepared ({len(df)} gradable images).")
            return

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    tasks_grad, ungrad_rows = [], []

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for split in ("train", "valid", "test"):
            txt_url = f"{HF_BASE}/{split}.txt"
            text = client.get(txt_url).text.strip()
            for line in text.splitlines():
                fname, lbl_str = line.strip().split()
                lbl = int(lbl_str)
                if lbl == 5:
                    ungrad_rows.append({"split": split, "filename": fname, "label": 5})
                else:
                    tasks_grad.append((split, fname, lbl))

    pd.DataFrame(ungrad_rows).to_csv(UNGRAD_CSV, index=False)
    print(f"Preparing {len(tasks_grad)} gradable DDR images (resuming existing files)...", flush=True)

    records = []
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(fetch_one, t) for t in tasks_grad]
        for f in as_completed(futs):
            res = f.result()
            if res is not None:
                records.append(res)
            done += 1
            if done % 1000 == 0 or done == len(tasks_grad):
                print(f"  DDR progress: {done}/{len(tasks_grad)} ({len(records)} ready)", flush=True)

    df = pd.DataFrame(records).sort_values(["split", "id"]).reset_index(drop=True)
    df.to_csv(CSV_PATH, index=False)
    print("Saved DDR labels:", CSV_PATH, "| Total:", len(df))
    print(df.groupby(["split", "diagnosis"]).size())


if __name__ == "__main__":
    main()
