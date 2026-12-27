"""Pre-crop black borders and resize all 5 cohorts to fast 288x288 cached JPEGs (q=96) once."""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v5 import CACHE_DIR, RP_DIR, crop_black_borders, load_5cohort_splits


def cache_one(row_tuple: tuple[int, str, str, str]) -> tuple[int, str]:
    idx, cohort, item_id, src_path = row_tuple
    out_dir = CACHE_DIR / cohort
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{item_id}.jpg"
    if not (out_path.exists() and out_path.stat().st_size > 800):
        bgr = cv2.imread(src_path)
        if bgr is None:
            print(f"[WARN] Unreadable image skipped: {src_path}", flush=True)
            return idx, ""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cropped = crop_black_borders(rgb)
        resized = cv2.resize(cropped, (288, 288), interpolation=cv2.INTER_AREA)
        tmp = out_path.with_suffix(".tmp.jpg")
        cv2.imwrite(str(tmp), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 96])
        tmp.replace(out_path)
    return idx, str(out_path)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_5cohort_splits(include_ddr=True)
    for split_name in ("train", "val", "test_all", "aptos_test", "idrid_test", "messidor2_test", "eyepacs_test", "test_4cohort", "ddr_test"):
        if split_name not in splits:
            continue
        df = splits[split_name].copy()
        tasks = [(i, str(r["cohort"]), str(r["id"]), str(r["img_path"])) for i, r in df.iterrows()]
        cache_paths = [""] * len(df)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for idx, cp in pool.map(cache_one, tasks):
                cache_paths[idx] = cp
        df["cache_path"] = cache_paths
        df = df[df["cache_path"] != ""].reset_index(drop=True)
        out_csv = CACHE_DIR / f"{split_name}.csv"
        df.to_csv(out_csv, index=False)
        print(f"Cached {split_name}: {len(df)} rows -> {out_csv.name}", flush=True)


if __name__ == "__main__":
    main()
