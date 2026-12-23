"""Stream-download nelsonsoh8/eyepacs-dr-balanced-896 shards, unpack max-512px JPEGs, delete temp parquets."""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "eyepacs_data"
IMG_DIR = OUT_DIR / "images"
CSV_PATH = OUT_DIR / "labels.csv"

SHARDS = [
    ("train", "data/train-00000-of-00005.parquet"),
    ("train", "data/train-00001-of-00005.parquet"),
    ("train", "data/train-00002-of-00005.parquet"),
    ("train", "data/train-00003-of-00005.parquet"),
    ("train", "data/train-00004-of-00005.parquet"),
    ("val", "data/validation-00000-of-00001.parquet"),
    ("test", "data/test-00000-of-00001.parquet"),
]


def download_with_resume(url: str, dest: Path) -> None:
    cmd = [
        "curl",
        "-4",
        "-fSL",
        "-C",
        "-",
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "--speed-limit",
        "10240",
        "--speed-time",
        "20",
        "-o",
        str(dest),
        url,
    ]
    for attempt in range(4):
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0:
            return
        print(f"curl attempt {attempt + 1} returned {proc.returncode}, retrying...", flush=True)
    raise RuntimeError(f"Failed to download {url}")


def extract_label(val) -> int:
    if isinstance(val, dict):
        for k in ("label", "value", "id"):
            if k in val:
                return int(val[k])
    return int(val)


def main():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        if len(df) >= 3500 and Path(df["img_path"].iloc[0]).exists():
            print(f"EyePACS balanced already extracted ({len(df)} images).")
            return

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    global_idx = 0

    for shard_idx, (split_name, rel) in enumerate(SHARDS, 1):
        url = f"https://huggingface.co/datasets/nelsonsoh8/eyepacs-dr-balanced-896/resolve/main/{rel}"
        tmp_pq = OUT_DIR / f"tmp_eyepacs_{shard_idx}.parquet"
        print(f"Downloading shard {shard_idx}/{len(SHARDS)} ({split_name}): {rel} ...", flush=True)
        download_with_resume(url, tmp_pq)

        try:
            pdf = pq.read_table(tmp_pq).to_pandas()
        except Exception as err:
            print(f"Corrupt parquet {tmp_pq.name} ({err}); re-downloading...", flush=True)
            tmp_pq.unlink(missing_ok=True)
            download_with_resume(url, tmp_pq)
            pdf = pq.read_table(tmp_pq).to_pandas()

        for _, row in pdf.iterrows():
            img_info = row["image"]
            raw_bytes = img_info["bytes"] if isinstance(img_info, dict) else img_info
            out_path = IMG_DIR / f"eyepacs_{split_name}_{global_idx:04d}.jpg"
            if not out_path.exists():
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                w, h = im.size
                scale = min(1.0, 512.0 / max(w, h))
                if scale < 1.0:
                    im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                im.save(out_path, format="JPEG", quality=92)

            lbl_val = row["label_code"] if "label_code" in pdf.columns else row["label"]
            records.append(
                {
                    "id": f"eyepacs_{global_idx:04d}",
                    "split": split_name,
                    "diagnosis": extract_label(lbl_val),
                    "img_path": str(out_path),
                }
            )
            global_idx += 1

        tmp_pq.unlink(missing_ok=True)
        print(f"Extracted shard {shard_idx} ({len(pdf)} rows) and deleted parquet. Total: {global_idx}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(CSV_PATH, index=False)
    print("Done! Total EyePACS Balanced images:", len(df))
    print(df.groupby(["split", "diagnosis"]).size())


if __name__ == "__main__":
    main()
