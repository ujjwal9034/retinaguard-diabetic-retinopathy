"""Build rim-cleaned 320x320 cache and unbiased camera-stratified DDR splits for RetinaGuard V6."""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v6 import CACHE_DIR, crop_and_clean_rim, load_5cohort_unbiased_splits


def cache_one(row_tuple: tuple[int, str, str, str]) -> tuple[int, str]:
    idx, cohort, item_id, src_path = row_tuple
    out_dir = CACHE_DIR / cohort
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{item_id}.jpg"
    if not (out_path.exists() and out_path.stat().st_size > 800):
        bgr = cv2.imread(src_path)
        if bgr is None:
            return idx, ""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cleaned = crop_and_clean_rim(rgb, size=320, tol=12)
        tmp = out_path.with_suffix(".tmp.jpg")
        cv2.imwrite(str(tmp), cv2.cvtColor(cleaned, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 97])
        tmp.replace(out_path)
    return idx, str(out_path)


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_5cohort_unbiased_splits()
    for split_name, df in splits.items():
        df = df.copy()
        tasks = [(i, str(r["cohort"]), str(r["id"]), str(r["img_path"])) for i, r in df.iterrows()]
        cache_paths = [""] * len(df)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for idx, cp in pool.map(cache_one, tasks):
                cache_paths[idx] = cp
        df["cache_path"] = cache_paths
        df = df[df["cache_path"] != ""].reset_index(drop=True)
        out_csv = CACHE_DIR / f"{split_name}.csv"
        df.to_csv(out_csv, index=False)
        print(f"Cached {split_name:15s}: {len(df):5d} rows", flush=True)

    # Sanity-check camera balance in DDR splits
    for s in ("train", "val", "ddr_test"):
        sdf = pd.read_csv(CACHE_DIR / f"{s}.csv")
        ddf = sdf[sdf["cohort"] == "ddr"].copy()
        ddf["cam"] = ddf["id"].str.contains("2017").map({True: "2017*", False: "007*"})
        print(f"\nDDR cam x diagnosis in {s}:")
        print(pd.crosstab(ddf["cam"], ddf["diagnosis"]))


if __name__ == "__main__":
    main()
