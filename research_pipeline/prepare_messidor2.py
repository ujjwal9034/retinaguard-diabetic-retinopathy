"""Stream-download sngsfydy/Messidor2 parquet shards, extract resized images + labels, and delete raw parquets to save disk."""
import io
import subprocess
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "messidor2_data"
IMG_DIR = OUT_DIR / "images"
CSV_PATH = OUT_DIR / "labels.csv"

SHARDS = [
    "data/train-00000-of-00005-f958d76e75bf705c.parquet",
    "data/train-00001-of-00005-0fa8361ab05b2a45.parquet",
    "data/train-00002-of-00005-104e7730832fa245.parquet",
    "data/train-00003-of-00005-cb00a6475ea4a720.parquet",
    "data/train-00004-of-00005-cc2865183f39af37.parquet",
]


def download_with_resume(url: str, dest: Path) -> None:
    cmd = [
        "curl",
        "-4",
        "-fSL",
        "-C",
        "-",
        "--retry",
        "6",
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
    for attempt in range(3):
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0:
            return
        print(f"curl attempt {attempt + 1} returned {proc.returncode}, retrying...", flush=True)
    raise RuntimeError(f"Failed to download {url}")


def main():
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        if len(df) >= 1700 and Path(df["img_path"].iloc[0]).exists():
            print(f"Messidor-2 already extracted ({len(df)} images).")
            return

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    global_idx = 0

    for shard_idx, rel in enumerate(SHARDS, 1):
        url = f"https://huggingface.co/datasets/sngsfydy/Messidor2/resolve/main/{rel}"
        tmp_pq = OUT_DIR / f"tmp_shard_{shard_idx}.parquet"
        print(f"Downloading shard {shard_idx}/{len(SHARDS)}: {rel} ...", flush=True)
        download_with_resume(url, tmp_pq)

        try:
            pdf = pq.read_table(tmp_pq).to_pandas()
        except Exception as err:
            print(f"Corrupt/partial parquet {tmp_pq.name} ({err}); re-downloading cleanly...", flush=True)
            tmp_pq.unlink(missing_ok=True)
            download_with_resume(url, tmp_pq)
            pdf = pq.read_table(tmp_pq).to_pandas()
        for _, row in pdf.iterrows():
            img_info = row["image"]
            raw_bytes = img_info["bytes"] if isinstance(img_info, dict) else img_info
            out_path = IMG_DIR / f"messidor2_{global_idx:04d}.jpg"
            if not out_path.exists():
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                w, h = im.size
                scale = min(1.0, 512.0 / max(w, h))
                if scale < 1.0:
                    im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                im.save(out_path, format="JPEG", quality=92)
            records.append(
                {
                    "id": f"messidor2_{global_idx:04d}",
                    "diagnosis": int(row["label"]),
                    "img_path": str(out_path),
                }
            )
            global_idx += 1

        tmp_pq.unlink(missing_ok=True)
        print(f"Extracted shard {shard_idx} ({len(pdf)} rows) and deleted temp parquet. Total so far: {global_idx}")

    df = pd.DataFrame(records)
    df.to_csv(CSV_PATH, index=False)
    print("Done! Total Messidor-2 images:", len(df))
    print(df["diagnosis"].value_counts().sort_index())


if __name__ == "__main__":
    main()
