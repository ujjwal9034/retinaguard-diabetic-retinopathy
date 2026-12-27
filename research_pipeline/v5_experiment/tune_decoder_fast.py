"""Fast 1-second ablation of Ensemble blending & decoding strategies on saved val_test_probs.npz."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score, confusion_matrix

EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache_crop320"
data = np.load(EXP_DIR / "val_test_probs.npz")
pv_val, pd_val, y_val = data["pv_val"], data["pd_val"], data["y_val"]
pv_test, pd_test, y_test = data["pv_test"], data["pd_test"], data["y_test"]

test_df = pd.read_csv(CACHE_DIR / "test_all.csv")

def report(tag: str, probs: np.ndarray, preds: np.ndarray, mask=None):
    yt = y_test if mask is None else y_test[mask]
    pr = preds if mask is None else preds[mask]
    pb = probs if mask is None else probs[mask]
    cm = confusion_matrix(yt, pr, labels=[0,1,2,3,4])
    rec = [round(cm[i,i]/max(1, cm[i].sum())*100, 1) for i in range(5)]
    y_ref = (yt >= 2).astype(int)
    p_ref = (pr >= 2).astype(int)
    print(f"[{tag}] n={len(yt)} Acc={accuracy_score(yt, pr)*100:.2f}% | QWK={cohen_kappa_score(yt, pr, weights='quadratic'):.4f} | F1={f1_score(yt, pr, average='macro'):.4f} | RefSens={recall_score(y_ref, p_ref)*100:.1f}% Spec={recall_score(1-y_ref, 1-p_ref)*100:.1f}% | Rec={rec}")

def decode_hybrid(probs: np.ndarray, t_dr: float, t_ref: float, t_sev: float, t_pdr: float) -> np.ndarray:
    """Clinical cumulative safety decoder: keeps Argmax when peaked, prevents DR vote-splitting."""
    pred = probs.argmax(axis=1).copy()
    p_ge1 = probs[:, 1:].sum(axis=1)
    p_ge2 = probs[:, 2:].sum(axis=1)
    p_ge3 = probs[:, 3:].sum(axis=1)
    p_4 = probs[:, 4]
    pred[(pred == 0) & (p_ge1 >= t_dr)] = 1
    pred[(pred < 2) & (p_ge2 >= t_ref)] = 2
    pred[(pred < 3) & (p_ge3 >= t_sev)] = 3
    pred[(pred < 4) & (p_4 >= t_pdr)] = 4
    return pred

# Sweep cumulative guard on Val ONLY
best_sc, best_cfg = -1.0, None
for w in [0.55, 0.60, 0.65, 0.70]:
    pv = w * pv_val + (1.0 - w) * pd_val
    for t_dr in [0.50, 0.55, 0.60]:
        for t_ref in [0.45, 0.50, 0.55]:
            for t_sev in [0.42, 0.48, 0.55]:
                for t_pdr in [0.40, 0.48]:
                    pr = decode_hybrid(pv, t_dr, t_ref, t_sev, t_pdr)
                    sc = 0.45 * cohen_kappa_score(y_val, pr, weights="quadratic") + 0.30 * f1_score(y_val, pr, average="macro") + 0.25 * accuracy_score(y_val, pr)
                    if sc > best_sc:
                        best_sc = sc
                        best_cfg = (w, t_dr, t_ref, t_sev, t_pdr)

print("Best Val Hybrid Config (w, t_dr, t_ref, t_sev, t_pdr):", best_cfg)
w, t_dr, t_ref, t_sev, t_pdr = best_cfg
p_blend = w * pv_test + (1.0 - w) * pd_test
pr_arg = p_blend.argmax(axis=1)
pr_hyb = decode_hybrid(p_blend, t_dr, t_ref, t_sev, t_pdr)

print("\n--- Test_All (5,028) ---")
report("Argmax Blend", p_blend, pr_arg)
report("Hybrid Guard", p_blend, pr_hyb)

print("\n--- Per Cohort (Hybrid Guard) ---")
for cname in ["aptos", "idrid", "messidor2", "eyepacs", "ddr"]:
    report(cname, p_blend, pr_hyb, (test_df["cohort"] == cname).values)
report("test_4cohort", p_blend, pr_hyb, (test_df["cohort"] != "ddr").values)
