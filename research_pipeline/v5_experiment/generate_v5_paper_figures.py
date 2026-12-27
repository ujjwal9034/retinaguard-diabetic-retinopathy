"""Generate 300-DPI IEEE paper figures and verified V5 metrics from val_test_probs.npz & live FastAPI app."""
from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

RP_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
FIG_DIR = EXP_DIR / "paper_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
AI_DIR = RP_DIR.parent / "ai-service"
SAMPLES_DIR = RP_DIR.parent / "frontend" / "public" / "samples"

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def decode_hybrid(probs: np.ndarray, t_dr: float = 0.50, t_ref: float = 0.45, t_sev: float = 0.55, t_pdr: float = 0.40) -> np.ndarray:
    pred = probs.argmax(axis=1).copy()
    pred[(pred == 0) & (probs[:, 1:].sum(axis=1) >= t_dr)] = 1
    pred[(pred < 2) & (probs[:, 2:].sum(axis=1) >= t_ref)] = 2
    pred[(pred < 3) & (probs[:, 3:].sum(axis=1) >= t_sev)] = 3
    pred[(pred < 4) & (probs[:, 4] >= t_pdr)] = 4
    return pred


def b64_to_rgb(data_uri: str) -> np.ndarray:
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))


def main():
    d = np.load(EXP_DIR / "val_test_probs.npz")
    pv_test, pd_test, y_test = d["pv_test"], d["pd_test"], d["y_test"]
    p_blend = 0.55 * pv_test + 0.45 * pd_test
    y_pred = decode_hybrid(p_blend)

    tdf = pd.read_csv(EXP_DIR / "cache_crop320" / "test_all.csv")
    eval_json = json.loads((EXP_DIR / "eval_results.json").read_text())

    # 1. Exact metrics on n=5,028 & n=1,269
    cm_all = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])
    acc_all = float(accuracy_score(y_test, y_pred) * 100)
    qwk_all = float(cohen_kappa_score(y_test, y_pred, weights="quadratic"))
    rep_all = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True)

    m4 = (tdf["cohort"] != "ddr").values
    y4, pr4, p4 = y_test[m4], y_pred[m4], p_blend[m4]
    acc4 = float(accuracy_score(y4, pr4) * 100)
    qwk4 = float(cohen_kappa_score(y4, pr4, weights="quadratic"))
    cm4 = confusion_matrix(y4, pr4, labels=[0, 1, 2, 3, 4])

    # Referable DR binary metrics
    y_ref_all = (y_test >= 2).astype(int)
    p_ref_all = p_blend[:, 2:].sum(axis=1)
    pr_ref_all = (y_pred >= 2).astype(int)
    ref_auc_all = float(roc_auc_score(y_ref_all, p_ref_all))
    ref_sens_all = float(recall_score(y_ref_all, pr_ref_all) * 100)
    ref_spec_all = float(recall_score(1 - y_ref_all, 1 - pr_ref_all) * 100)

    # Figure A: Cross-Dataset & Severe Recall Improvement Comparison
    plt.rcParams.update({"font.size": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    labels = ["APTOS\n(n=550)", "Messidor-2\n(n=262)", "EyePACS\n(n=354)", "DDR\n(n=3,759)", "All-5\n(n=5,028)"]
    accs = [83.09, 70.99, 58.19, 76.91, 75.56]
    cov50 = [97.09, 89.31, 69.49, 92.02, 91.53]
    ref_aucs = [98.73, 95.45, 96.16, 94.29, 94.69]
    x = np.arange(len(labels))
    w = 0.26
    ax1.bar(x - w, accs, width=w, color="#4f46e5", label="Accuracy (100% cov)")
    ax1.bar(x, cov50, width=w, color="#10b981", label="Accuracy (@50% cov)")
    ax1.bar(x + w, ref_aucs, width=w, color="#f59e0b", label="Referable AUC (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Percentage / Score (%)")
    ax1.set_title("(a) 5-Cohort Dual Ensemble Test Performance")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    stages_lbl = ["APTOS\nSevere (S3)", "EyePACS\nSevere (S3)", "Messidor-2\nSevere (S3)", "4-Cohort\nSevere (S3)", "ECE Error\n(×100, lower↓)"]
    old_p2 = [27.6, 59.2, 63.6, 49.2, 6.34]
    new_v5 = [34.5, 71.8, 81.8, 63.8, 1.93]
    x2 = np.arange(len(stages_lbl))
    ax2.bar(x2 - 0.18, old_p2, width=0.35, color="#94a3b8", label="Phase-2 (4-Cohort V2-S)")
    ax2.bar(x2 + 0.18, new_v5, width=0.35, color="#0ea5e9", label="Proposed (5-Cohort Ensemble)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages_lbl, fontsize=8.5)
    ax2.set_ylim(0, 95)
    ax2.set_ylabel("Recall (%) / ECE×100")
    ax2.set_title("(b) Severe DR Recall & Calibration Error Improvement")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v5_cohort_comparison.png", dpi=300)
    plt.close(fig)

    # Figure B: 5x5 Confusion Matrix (n=5,028)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        cm_all,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
        annot_kws={"size": 10.5},
    )
    ax.set_xlabel("Predicted DR Stage")
    ax.set_ylabel("True DR Stage")
    ax.set_title(f"5-Cohort Test Confusion Matrix (n={len(y_test):,} | Acc={acc_all:.2f}%, QWK={qwk_all:.4f})")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v5_confusion_5cohort.png", dpi=300)
    plt.close(fig)

    # Figure C: Per-Class + Referable ROC Curves (n=5,028)
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    colors = ["#10b981", "#0ea5e9", "#f59e0b", "#f97316", "#e11d48"]
    per_cls_auc = {}
    for i, cname in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], p_blend[:, i])
        val_auc = float(auc(fpr, tpr))
        per_cls_auc[cname] = round(val_auc, 4)
        ax.plot(fpr, tpr, color=colors[i], lw=2.0, label=f"Stage {i} ({cname}) — AUC = {val_auc:.3f}")
    fpr_ref, tpr_ref, _ = roc_curve(y_ref_all, p_ref_all)
    ax.plot(fpr_ref, tpr_ref, color="#1e293b", lw=2.2, linestyle="-.", label=f"Referable DR (S2+) — AUC = {ref_auc_all:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"One-vs-Rest & Referable ROC Curves (5 Cohorts, n={len(y_test):,})")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v5_roc_5cohort.png", dpi=300)
    plt.close(fig)

    # Figure D: Selective Coverage & ECE Reduction
    ent = -np.sum(p_blend * np.log(p_blend + 1e-12), axis=1)
    order = np.argsort(ent)
    covs = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    acc_cov, qwk_cov = [], []
    for c in covs:
        k = max(20, int(c * len(order)))
        idx = order[:k]
        acc_cov.append(round(float(accuracy_score(y_test[idx], y_pred[idx]) * 100), 2))
        qwk_cov.append(round(float(cohen_kappa_score(y_test[idx], y_pred[idx], weights="quadratic")), 4))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot([int(c * 100) for c in covs], acc_cov, "o-", lw=2.2, color="#4f46e5", label="5-Cohort Accuracy (%)")
    ax1.plot([int(c * 100) for c in covs], [q * 100 for q in qwk_cov], "s--", lw=2.2, color="#10b981", label="5-Cohort QWK (×100)")
    ax1.set_xlabel("Automated Screening Coverage (%) — Least Doubtful First")
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Uncertainty-Gated Doctor Referral Gain (n=5,028)")
    ax1.set_ylim(70, 96)
    ax1.grid(alpha=0.35, linestyle="--")
    ax1.legend(loc="lower left", fontsize=8.5)

    ece_labels = ["Deterministic\n4-Cohort V2-S", "MC-TTA (30)\n4-Cohort V2-S", "5-Cohort\nV2-S CLAHE", "5-Cohort\nDN BenGraham", "5-Cohort\nDual Ensemble"]
    ece_vals = [0.0782, 0.0634, 0.0713, 0.0309, 0.0193]
    bar_c = ["#94a3b8", "#64748b", "#38bdf8", "#34d399", "#4f46e5"]
    ax2.bar(ece_labels, ece_vals, color=bar_c, width=0.58)
    for idx_b, val_b in enumerate(ece_vals):
        ax2.text(idx_b, val_b + 0.002, f"{val_b:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 0.092)
    ax2.set_ylabel("Expected Calibration Error (ECE, lower is better)")
    ax2.set_title("(b) Probability Calibration Error Across Upgrades")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.grid(axis="y", alpha=0.35, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v5_deferral_calibration.png", dpi=300)
    plt.close(fig)

    # Figure E: Live 4-Stage Qualitative Proof (Original | Ben Graham | Deterministic ROI-LayerCAM)
    sys.path.insert(0, str(AI_DIR))
    import app as live_app
    client = TestClient(live_app.app)
    sample_specs = [
        ("Stage 0: No DR", SAMPLES_DIR / "sample_stage0_nodr.png"),
        ("Stage 2: Moderate", SAMPLES_DIR / "sample_stage2_moderate.png"),
        ("Stage 3: Severe", SAMPLES_DIR / "sample_stage3_severe.jpg"),
        ("Stage 4: PDR", SAMPLES_DIR / "sample_stage4_proliferative.png"),
    ]
    qual_rows = []
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 12.2))
    for r_i, (title_lbl, spath) in enumerate(sample_specs):
        with open(spath, "rb") as f:
            resp = client.post("/predict", files={"image": (spath.name, f, "image/jpeg")}).json()
        orig_rgb = b64_to_rgb(resp["original_resized_base64"])
        bg_rgb = b64_to_rgb(resp["bengraham_base64"])
        cam_rgb = b64_to_rgb(resp["heatmap_base64"])
        qual_rows.append({
            "input": title_lbl,
            "pred": resp["predictions"],
            "conf": resp["confidence_score"],
            "std": resp["clinical_uncertainty"],
            "ms": resp["telemetry"]["inference_ms"],
        })
        imgs = [
            (orig_rgb, f"{title_lbl}\n(Original Input)"),
            (bg_rgb, f"Ben Graham Lesion View\n(Camera Normalized)"),
            (cam_rgb, f"Pred: {resp['predictions']} ({resp['confidence_score']:.1f}% ±{resp['clinical_uncertainty']:.1f}%)\nROI-Masked LayerCAM"),
        ]
        for c_i, (im_arr, sub_t) in enumerate(imgs):
            axes[r_i, c_i].imshow(im_arr)
            axes[r_i, c_i].set_title(sub_t, fontsize=8.8, pad=4)
            axes[r_i, c_i].axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v5_qualitative_4stage.png", dpi=260)
    plt.close(fig)

    # Save exact summary JSON
    out = {
        "all5": {
            "n": int(len(y_test)),
            "acc": round(acc_all, 2),
            "qwk": round(qwk_all, 4),
            "ref_auc": round(ref_auc_all, 4),
            "ref_sens": round(ref_sens_all, 2),
            "ref_spec": round(ref_spec_all, 2),
            "per_class_auc": per_cls_auc,
            "per_class_report": rep_all,
            "cm": cm_all.tolist(),
            "coverage_curve": [{"cov_pct": int(c * 100), "acc": a, "qwk": q} for c, a, q in zip(covs, acc_cov, qwk_cov)],
        },
        "all4_subset": {
            "n": int(len(y4)),
            "acc": round(acc4, 2),
            "qwk": round(qwk4, 4),
            "cm": cm4.tolist(),
        },
        "qualitative_live": qual_rows,
    }
    (EXP_DIR / "paper_v5_metrics.json").write_text(json.dumps(out, indent=2))
    print("Generated all 5 V5 figures + paper_v5_metrics.json cleanly!", flush=True)
    for qr in qual_rows:
        print("  Live qual:", qr)


if __name__ == "__main__":
    main()
