"""Single-pass cached evaluation of Model 1 (CLAHE V2-S), Model 2 (BenGraham DenseNet-121), Ensemble, and Friend Images."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v5 import (
    CACHE_DIR,
    CLASSES,
    EXP_DIR,
    MultiCohortRetinalDataset,
    apply_bengraham_fundus,
    apply_clahe_fundus,
    build_backbone,
    compute_metrics,
    crop_black_borders,
)

CKPT_DIR = EXP_DIR / "checkpoints"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

FRIEND_IMAGES = [
    ("Mod #1", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102453013_128d3111.jpg", 2),
    ("Mod #2", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102456028_a1f079d7.jpg", 2),
    ("Sev #1", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102480409_b3052b4a.jpg", 3),
    ("Sev #2", "/Users/ujjwalpratapsingh/.gemini/antigravity/brain/7d3ddb94-083f-411c-8fd4-f78cdc0a9435/.user_uploaded/media_1798102484858_f28e2269.jpg", 3),
]


def enable_dropout(m: torch.nn.Module):
    for layer in m.modules():
        if layer.__class__.__name__.startswith("Dropout"):
            layer.train()


def predict_mc(model: torch.nn.Module, df: pd.DataFrame, mode: str, mc_passes: int = 6) -> tuple[np.ndarray, np.ndarray]:
    ds = MultiCohortRetinalDataset(df, mode=mode, img_size=288, train=False, use_cache=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model.eval()
    enable_dropout(model)
    all_probs, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            xf = torch.flip(x, dims=[3])
            pass_p = []
            for p_idx in range(mc_passes):
                inp = xf if p_idx % 2 == 1 else x
                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type in ("mps", "cuda"))):
                    out = model(inp)
                pass_p.append(F.softmax(out.float(), dim=1).cpu().numpy())
            all_probs.append(np.stack(pass_p, axis=0).mean(axis=0))
            all_y.extend(y.numpy())
    return np.vstack(all_probs), np.array(all_y)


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


def tune_on_val(p_v2s: np.ndarray, p_dn: np.ndarray | None, y_val: np.ndarray) -> tuple[float, list[float], float]:
    """Tune ensemble weight using Argmax AND also check optional Exp-Grade cutoffs strictly on Val."""
    best_w_arg, best_s_arg = 1.0, -1.0
    best_w_exp, best_b, best_s_exp = 1.0, [], -1.0
    weights = [1.0, 0.75, 0.65, 0.55, 0.50, 0.40, 0.0] if p_dn is not None else [1.0]
    for w in weights:
        p = w * p_v2s + (1.0 - w) * p_dn if p_dn is not None else p_v2s
        m_arg = compute_metrics(y_val, p)
        s_arg = 0.50 * m_arg["qwk"] + 0.30 * m_arg["macro_f1"] + 0.20 * (m_arg["acc"] / 100.0)
        if s_arg > best_s_arg:
            best_s_arg, best_w_arg = s_arg, w

        exp_v = np.sum(p * np.arange(5), axis=1)
        for t1 in [0.55, 0.65, 0.75]:
            for t2 in [1.35, 1.45, 1.55]:
                for t3 in [2.25, 2.35, 2.45]:
                    for t4 in [3.25, 3.35, 3.45]:
                        pr = np.digitize(exp_v, [t1, t2, t3, t4])
                        qwk = cohen_kappa_score(y_val, pr, weights="quadratic")
                        f1 = f1_score(y_val, pr, average="macro")
                        acc = accuracy_score(y_val, pr)
                        sc = 0.50 * qwk + 0.30 * f1 + 0.20 * acc
                        if sc > best_s_exp:
                            best_s_exp, best_w_exp, best_b = sc, w, [t1, t2, t3, t4]
    return best_w_arg, best_b, best_w_exp


def decode_preds(probs: np.ndarray, bounds: list[float]) -> np.ndarray:
    if not bounds:
        return probs.argmax(axis=1)
    exp_s = np.sum(probs * np.arange(5), axis=1)
    return np.digitize(exp_s, bounds)


def eval_slice(yt: np.ndarray, probs: np.ndarray, bounds: list[float] | None = None) -> dict:
    preds = decode_preds(probs, bounds or [])
    m = compute_metrics(yt, probs, pred_override=preds)
    y_ref = (yt >= 2).astype(int)
    p_ref_pred = (preds >= 2).astype(int)
    m["ece"] = compute_ece(yt, probs)
    m["ref_sens"] = round(float(recall_score(y_ref, p_ref_pred) * 100), 2)
    m["ref_spec"] = round(float(recall_score(1 - y_ref, 1 - p_ref_pred) * 100), 2)
    m["cov70_acc"], m["cov70_qwk"] = selective_metrics(yt, probs, preds, 0.70)
    m["cov50_acc"], m["cov50_qwk"] = selective_metrics(yt, probs, preds, 0.50)
    return m


def main():
    t0 = time.perf_counter()
    v2s_ckpt = CKPT_DIR / "v2s_5cohort_clahe_best.pth"
    dn_ckpt = CKPT_DIR / "densenet121_5cohort_bengraham_best.pth"
    assert v2s_ckpt.exists(), f"Missing {v2s_ckpt}"
    has_dn = dn_ckpt.exists()

    v2s = build_backbone("efficientnet_v2_s", ckpt_path=v2s_ckpt, device=DEVICE)
    dn = build_backbone("densenet121", ckpt_path=dn_ckpt, device=DEVICE) if has_dn else None

    val_df = pd.read_csv(CACHE_DIR / "val.csv")
    pv_val, y_val = predict_mc(v2s, val_df, "clahe", mc_passes=4)
    pd_val, _ = predict_mc(dn, val_df, "bengraham", mc_passes=4) if dn is not None else (None, None)

    best_w_arg, best_bounds, best_w_exp = tune_on_val(pv_val, pd_val, y_val)
    print(f"Tuned on Val (n={len(y_val)}): best_w_argmax={best_w_arg} | best_w_exp={best_w_exp}, exp_bounds={best_bounds}", flush=True)

    test_df = pd.read_csv(CACHE_DIR / "test_all.csv")
    pv_test, y_test = predict_mc(v2s, test_df, "clahe", mc_passes=6)
    pd_test, _ = predict_mc(dn, test_df, "bengraham", mc_passes=6) if dn is not None else (None, None)

    np.savez_compressed(EXP_DIR / "val_test_probs.npz", pv_val=pv_val, pd_val=pd_val, y_val=y_val, pv_test=pv_test, pd_test=pd_test, y_test=y_test)

    p_arg = best_w_arg * pv_test + (1.0 - best_w_arg) * pd_test if pd_test is not None else pv_test
    p_exp = best_w_exp * pv_test + (1.0 - best_w_exp) * pd_test if pd_test is not None else pv_test

    results = {
        "val_tuning": {"n": int(len(y_val)), "w_argmax": best_w_arg, "w_exp": best_w_exp, "exp_bounds": best_bounds},
        "argmax_ensemble": {},
        "exp_calibrated_ensemble": {},
        "single_models_test_all": {},
    }

    if pd_test is not None:
        m_v2s = eval_slice(y_test, pv_test, [])
        m_dn = eval_slice(y_test, pd_test, [])
        results["single_models_test_all"]["v2s_clahe"] = m_v2s
        results["single_models_test_all"]["densenet_bengraham"] = m_dn
        print(f"[Single V2S CLAHE test_all] Acc={m_v2s['acc']}% QWK={m_v2s['qwk']} F1={m_v2s['macro_f1']} RefAUC={m_v2s['ref_auc']} Recalls={m_v2s['recalls']}")
        print(f"[Single DN BenGraham test_all] Acc={m_dn['acc']}% QWK={m_dn['qwk']} F1={m_dn['macro_f1']} RefAUC={m_dn['ref_auc']} Recalls={m_dn['recalls']}")

    masks = {
        "aptos_test": (test_df["cohort"] == "aptos").values,
        "idrid_test": (test_df["cohort"] == "idrid").values,
        "messidor2_test": (test_df["cohort"] == "messidor2").values,
        "eyepacs_test": (test_df["cohort"] == "eyepacs").values,
        "ddr_test": (test_df["cohort"] == "ddr").values,
        "test_4cohort": (test_df["cohort"] != "ddr").values,
        "test_all": np.ones(len(test_df), dtype=bool),
    }
    print("\n--- Ensemble (Argmax Decoding) ---")
    for sname, mask in masks.items():
        m = eval_slice(y_test[mask], p_arg[mask], [])
        results["argmax_ensemble"][sname] = m
        print(f"[{sname}] n={m['n']} | Acc={m['acc']}% | QWK={m['qwk']} | F1={m['macro_f1']} | RefAUC={m['ref_auc']} (Sens {m['ref_sens']}%, Spec {m['ref_spec']}%) | @50%={m['cov50_acc']}% ({m['cov50_qwk']}) | Recalls={m['recalls']}")

    print("\n--- Ensemble (Expected-Grade Calibrated Decoding) ---")
    for sname, mask in masks.items():
        m = eval_slice(y_test[mask], p_exp[mask], best_bounds)
        results["exp_calibrated_ensemble"][sname] = m
        print(f"[{sname}] n={m['n']} | Acc={m['acc']}% | QWK={m['qwk']} | F1={m['macro_f1']} | RefAUC={m['ref_auc']} (Sens {m['ref_sens']}%, Spec {m['ref_spec']}%) | @50%={m['cov50_acc']}% ({m['cov50_qwk']}) | Recalls={m['recalls']}")

    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((288, 288)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    v2s.eval(); enable_dropout(v2s)
    if dn is not None:
        dn.eval(); enable_dropout(dn)
    friend_out = []
    print("\n--- Friend Uploaded Images (30 MC-TTA passes) ---")
    for label, p, gt in FRIEND_IMAGES:
        raw = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        cropped = crop_black_borders(raw)
        c_t = tf(apply_clahe_fundus(cropped, 288, already_cropped=True)).unsqueeze(0).to(DEVICE)
        cf = torch.flip(c_t, [3])
        with torch.no_grad():
            pv = np.mean([F.softmax(v2s(cf if i % 2 else c_t).float(), dim=1).cpu().numpy()[0] for i in range(30)], axis=0)
            if dn is not None:
                b_t = tf(apply_bengraham_fundus(cropped, 288, already_cropped=True)).unsqueeze(0).to(DEVICE)
                bf = torch.flip(b_t, [3])
                pdn = np.mean([F.softmax(dn(bf if i % 2 else b_t).float(), dim=1).cpu().numpy()[0] for i in range(30)], axis=0)
                probs = best_w_arg * pv + (1.0 - best_w_arg) * pdn
            else:
                probs = pv
        pred_arg = int(probs.argmax())
        pred_cal = int(decode_preds(probs[None, :], best_bounds)[0])
        exp_s = float(np.sum(probs * np.arange(5)))
        friend_out.append({"label": label, "true": gt, "pred_argmax": pred_arg, "pred_calibrated": pred_cal, "exp_grade": round(exp_s, 2), "probs": [round(float(x * 100), 1) for x in probs]})
        print(f"  {label} (True S{gt}) -> Argmax S{pred_arg} ({CLASSES[pred_arg]}) | Calibrated S{pred_cal} ({CLASSES[pred_cal]}) | Exp={exp_s:.2f} | Probs={[round(float(x*100), 1) for x in probs]}")
    results["friend_images"] = friend_out

    (EXP_DIR / "eval_results.json").write_text(json.dumps(results, indent=2))
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {EXP_DIR / 'eval_results.json'}")


if __name__ == "__main__":
    main()
