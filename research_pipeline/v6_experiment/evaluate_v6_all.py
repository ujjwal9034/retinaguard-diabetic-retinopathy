"""Evaluate V6 3-model heterogeneous ensemble (EffNetV2-S CLAHE + ConvNeXt-Tiny BenGraham + DenseNet-121 BenGraham)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v6 import (
    CACHE_DIR,
    CLASSES,
    EXP_DIR,
    MultiCohortV6Dataset,
    apply_bengraham_fundus,
    apply_clahe_fundus,
    build_backbone_v6,
    compute_metrics,
    crop_and_clean_rim,
)

CKPT_DIR = EXP_DIR / "checkpoints"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

FRIEND_IMAGES = [
    ("Mod #1", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102453013_128d3111.jpg", 2),
    ("Mod #2", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102456028_a1f079d7.jpg", 2),
    ("Sev #1", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102480409_b3052b4a.jpg", 3),
    ("Sev #2", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102484858_f28e2269.jpg", 3),
]


def predict_probs_4view(model: torch.nn.Module, df: pd.DataFrame, mode: str, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 4-view eval() TTA probabilities averaged across orig, hflip, vflip, hflip+vflip."""
    ds = MultiCohortV6Dataset(df, mode=mode, img_size=img_size, train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    model.eval()
    probs_all, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            xh = torch.flip(x, [3])
            xv = torch.flip(x, [2])
            xhv = torch.flip(xh, [2])
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type in ("mps", "cuda"))):
                p = 0.25 * (
                    F.softmax(model(x).float(), 1)
                    + F.softmax(model(xh).float(), 1)
                    + F.softmax(model(xv).float(), 1)
                    + F.softmax(model(xhv).float(), 1)
                )
            probs_all.append(p.cpu().numpy())
            ys.extend(y.numpy())
    return np.vstack(probs_all), np.array(ys)


def apply_power_scale(probs: np.ndarray, alpha: float) -> np.ndarray:
    p = np.power(np.clip(probs, 1e-8, 1.0), alpha)
    return p / p.sum(axis=1, keepdims=True)


def fit_power_alpha(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    def nll(a: float) -> float:
        pa = apply_power_scale(val_probs, a)
        return -float(np.mean(np.log(np.clip(pa[np.arange(len(y_val)), y_val], 1e-8, 1.0))))
    res = minimize_scalar(nll, bounds=(0.8, 1.5), method="bounded")
    return round(float(res.x), 4)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (m.sum() / len(y_true)) * abs(acc[m].mean() - conf[m].mean())
    return round(float(ece), 4)


def selective_metrics(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray, cov: float) -> tuple[float, float]:
    ent = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    k = max(10, int(cov * len(ent)))
    idx = np.argsort(ent)[:k]
    return round(float(accuracy_score(y_true[idx], preds[idx]) * 100), 2), round(float(cohen_kappa_score(y_true[idx], preds[idx], weights="quadratic")), 4)


def decode_hybrid(probs: np.ndarray, t_dr: float, t_ref: float, t_sev: float, t_pdr: float) -> np.ndarray:
    pred = probs.argmax(axis=1).copy()
    pred[(pred == 0) & (probs[:, 1:].sum(axis=1) >= t_dr)] = 1
    pred[(pred < 2) & (probs[:, 2:].sum(axis=1) >= t_ref)] = 2
    pred[(pred < 3) & (probs[:, 3:].sum(axis=1) >= t_sev)] = 3
    pred[(pred < 4) & (probs[:, 4] >= t_pdr)] = 4
    return pred


def eval_slice(yt: np.ndarray, probs: np.ndarray, preds: np.ndarray) -> dict:
    m = compute_metrics(yt, probs, pred_override=preds)
    y_ref = (yt >= 2).astype(int)
    p_ref = (preds >= 2).astype(int)
    m["ece"] = compute_ece(yt, probs)
    m["ref_sens"] = round(float(recall_score(y_ref, p_ref, zero_division=0) * 100), 2)
    m["ref_spec"] = round(float(recall_score(1 - y_ref, 1 - p_ref, zero_division=0) * 100), 2)
    m["cov70_acc"], m["cov70_qwk"] = selective_metrics(yt, probs, preds, 0.70)
    m["cov50_acc"], m["cov50_qwk"] = selective_metrics(yt, probs, preds, 0.50)
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-v2s-cnx", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    val_df = pd.read_csv(CACHE_DIR / "val.csv")
    test_df = pd.read_csv(CACHE_DIR / "test_all.csv")

    specs = [
        ("v2s", "efficientnet_v2_s", CKPT_DIR / "v6_v2s_clahe_320_best.pth", "clahe", 320),
        ("cnx", "convnext_tiny", CKPT_DIR / "v6_convnext_bg_288_best.pth", "bengraham", 288),
        ("dn", "densenet121", CKPT_DIR / "v6_densenet_bg_320_best.pth", "bengraham", 320),
    ]
    npz_path = EXP_DIR / "val_test_probs_v6.npz"
    cached_npz = dict(np.load(npz_path)) if (args.reuse_v2s_cnx and npz_path.exists()) else {}

    loaded = {}
    val_probs_map, test_probs_map = {}, {}
    y_val, y_test = cached_npz.get("y_val"), cached_npz.get("y_test")

    for key, arch, ckpt, mode, sz in specs:
        assert ckpt.exists(), f"Missing {ckpt}"
        m = build_backbone_v6(arch, ckpt_path=ckpt, device=DEVICE).eval()
        loaded[key] = (m, arch, mode, sz)
        if f"val_{key}" in cached_npz and f"test_{key}" in cached_npz and args.reuse_v2s_cnx and key in ("v2s", "cnx"):
            print(f"[REUSE] Cached 4-view probs for {key}", flush=True)
            val_probs_map[key] = cached_npz[f"val_{key}"]
            test_probs_map[key] = cached_npz[f"test_{key}"]
        else:
            print(f"[EVAL] Running deterministic 4-view TTA for {key}...", flush=True)
            pv, yv = predict_probs_4view(m, val_df, mode, sz)
            pt, yt = predict_probs_4view(m, test_df, mode, sz)
            val_probs_map[key] = pv
            test_probs_map[key] = pt
            if y_val is None:
                y_val = yv
            if y_test is None:
                y_test = yt

    keys = ["v2s", "cnx", "dn"]
    single_out = {}
    for k in keys:
        mt = eval_slice(y_test, test_probs_map[k], test_probs_map[k].argmax(1))
        single_out[k] = mt
        print(f"[Single {k}] test_all Acc={mt['acc']}% QWK={mt['qwk']} F1={mt['macro_f1']} ECE={mt['ece']} RefAUC={mt['ref_auc']} Rec={mt['recalls']}")

    # Tune weights strictly on Val
    best_sc, best_w = -1.0, {"v2s": 0.40, "cnx": 0.35, "dn": 0.25}
    for w1 in np.arange(0.30, 0.60, 0.05):
        for w2 in np.arange(0.20, 0.50, 0.05):
            w3 = round(1.0 - w1 - w2, 2)
            if 0.15 <= w3 <= 0.45:
                pv = w1 * val_probs_map["v2s"] + w2 * val_probs_map["cnx"] + w3 * val_probs_map["dn"]
                m = compute_metrics(y_val, pv)
                sc = 0.45 * m["qwk"] + 0.30 * m["macro_f1"] + 0.25 * (m["acc"] / 100.0)
                if sc > best_sc:
                    best_sc = sc
                    best_w = {"v2s": round(float(w1), 2), "cnx": round(float(w2), 2), "dn": round(float(w3), 2)}

    p_val_raw = sum(best_w[k] * val_probs_map[k] for k in keys)
    p_test_raw = sum(best_w[k] * test_probs_map[k] for k in keys)
    alpha = fit_power_alpha(p_val_raw, y_val)
    p_val_cal = apply_power_scale(p_val_raw, alpha)
    p_test_cal = apply_power_scale(p_test_raw, alpha)

    # Tune clean Hybrid Cumulative Guard strictly on Val with conservative cutoffs >= 0.50 so IDRiD/healthy accuracy stays sharp
    best_hc, best_cfg = -1.0, (0.54, 0.52, 0.52, 0.45)
    for t_dr in [0.52, 0.56, 0.60]:
        for t_ref in [0.50, 0.54, 0.58]:
            for t_sev in [0.50, 0.55, 0.60]:
                for t_pdr in [0.44, 0.50]:
                    pr = decode_hybrid(p_val_cal, t_dr, t_ref, t_sev, t_pdr)
                    sc = 0.45 * cohen_kappa_score(y_val, pr, weights="quadratic") + 0.25 * f1_score(y_val, pr, average="macro") + 0.30 * accuracy_score(y_val, pr)
                    if sc > best_hc:
                        best_hc = sc
                        best_cfg = (t_dr, t_ref, t_sev, t_pdr)

    print(f"\nTuned on Val (n={len(y_val)}): weights={best_w} | power_alpha={alpha} | hybrid_cfg={best_cfg}")
    t_dr, t_ref, t_sev, t_pdr = best_cfg
    pr_arg = p_test_cal.argmax(1)
    pr_hyb = decode_hybrid(p_test_cal, t_dr, t_ref, t_sev, t_pdr)

    np.savez_compressed(
        npz_path,
        p_val_blend=p_val_cal,
        p_test_blend=p_test_cal,
        y_val=y_val,
        y_test=y_test,
        **{f"val_{k}": val_probs_map[k] for k in keys},
        **{f"test_{k}": test_probs_map[k] for k in keys},
    )

    masks = {
        "aptos_test": (test_df["cohort"] == "aptos").values,
        "idrid_test": (test_df["cohort"] == "idrid").values,
        "messidor2_test": (test_df["cohort"] == "messidor2").values,
        "eyepacs_test": (test_df["cohort"] == "eyepacs").values,
        "ddr_test": (test_df["cohort"] == "ddr").values,
        "ddr_2017_test": ((test_df["cohort"] == "ddr") & test_df["id"].str.contains("2017")).values,
        "ddr_007_test": ((test_df["cohort"] == "ddr") & (~test_df["id"].str.contains("2017"))).values,
        "test_4cohort": (test_df["cohort"] != "ddr").values,
        "test_all": np.ones(len(test_df), dtype=bool),
    }

    out = {"weights": best_w, "power_alpha": alpha, "hybrid_cfg": best_cfg, "single_models": single_out, "argmax": {}, "hybrid": {}}
    print("\n--- V6 3-Model Ensemble Argmax (Calibrated) ---")
    for sname, msk in masks.items():
        mt = eval_slice(y_test[msk], p_test_cal[msk], pr_arg[msk])
        out["argmax"][sname] = mt
        print(f"  [{sname:15s}] n={mt['n']:4d} Acc={mt['acc']}% QWK={mt['qwk']} F1={mt['macro_f1']} RefAUC={mt['ref_auc']} ECE={mt['ece']} @50%={mt['cov50_acc']}% ({mt['cov50_qwk']}) Rec={mt['recalls']}")

    print("\n--- V6 3-Model Ensemble Hybrid Guard (Calibrated) ---")
    for sname, msk in masks.items():
        mt = eval_slice(y_test[msk], p_test_cal[msk], pr_hyb[msk])
        out["hybrid"][sname] = mt
        print(f"  [{sname:15s}] n={mt['n']:4d} Acc={mt['acc']}% QWK={mt['qwk']} F1={mt['macro_f1']} RefAUC={mt['ref_auc']} (Sens {mt['ref_sens']}% Spec {mt['ref_spec']}%) ECE={mt['ece']} @50%={mt['cov50_acc']}% Rec={mt['recalls']}")

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print("\n--- External Friend Images (3-Model Deterministic 4-View Eval) ---")
    friend_rows = []
    for lbl, fpath, gt in FRIEND_IMAGES:
        im = ImageOps.exif_transpose(Image.open(fpath)).convert("RGB")
        raw = np.array(im, dtype=np.uint8)
        probs_f = np.zeros(5, dtype=np.float64)
        for k in keys:
            mod, _, mode, sz = loaded[k]
            cleaned = crop_and_clean_rim(raw, size=sz, tol=12)
            proc = apply_clahe_fundus(cleaned, size=sz, already_cleaned=True) if mode == "clahe" else apply_bengraham_fundus(cleaned, size=sz, already_cleaned=True)
            t = tf(Image.fromarray(proc)).unsqueeze(0).to(DEVICE)
            views = torch.cat([t, torch.flip(t, [3]), torch.flip(t, [2]), torch.flip(torch.flip(t, [3]), [2])], dim=0)
            with torch.no_grad():
                p_k = torch.softmax(mod(views).float(), 1).mean(0).cpu().numpy()
            probs_f += best_w[k] * p_k
        probs_f = apply_power_scale(probs_f[None, :], alpha)[0]
        p_arg = int(probs_f.argmax())
        p_hyb = int(decode_hybrid(probs_f[None, :], t_dr, t_ref, t_sev, t_pdr)[0])
        friend_rows.append({"label": lbl, "true": gt, "pred_arg": p_arg, "pred_hyb": p_hyb, "probs": [round(float(x * 100), 1) for x in probs_f]})
        print(f"  {lbl} (S{gt}) -> Argmax S{p_arg} ({CLASSES[p_arg]}) | Hyb S{p_hyb} ({CLASSES[p_hyb]}) | Probs={[round(float(x*100), 1) for x in probs_f]}")
    out["friend_images"] = friend_rows

    (EXP_DIR / "eval_v6_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nDone in {time.perf_counter()-t0:.1f}s -> eval_v6_results.json")


if __name__ == "__main__":
    main()
