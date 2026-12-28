"""Generate 300-DPI V6 IEEE paper figures and verified metrics from val_test_probs_v6.npz & live V6 FastAPI."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import urllib.request
import mimetypes
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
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
SAMPLES_DIR = RP_DIR.parent / "frontend" / "public" / "samples"
AI_DIR = RP_DIR.parent / "ai-service"

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def decode_hybrid(probs: np.ndarray, t_dr: float = 0.52, t_ref: float = 0.50, t_sev: float = 0.55, t_pdr: float = 0.50) -> np.ndarray:
    pred = probs.argmax(axis=1).copy()
    pred[(pred == 0) & (probs[:, 1:].sum(axis=1) >= t_dr)] = 1
    pred[(pred < 2) & (probs[:, 2:].sum(axis=1) >= t_ref)] = 2
    pred[(pred < 3) & (probs[:, 3:].sum(axis=1) >= t_sev)] = 3
    pred[(pred < 4) & (probs[:, 4] >= t_pdr)] = 4
    return pred


def b64_to_rgb(data_uri: str) -> np.ndarray:
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))


def post_predict(path: Path) -> dict:
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    head = (
        "--" + boundary + "\r\n"
        + f'Content-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
        + f"Content-Type: {ctype}\r\n\r\n"
    ).encode()
    body = head + path.read_bytes() + ("\r\n--" + boundary + "--\r\n").encode()
    req = urllib.request.Request("http://127.0.0.1:8000/predict", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def main():
    d = np.load(EXP_DIR / "val_test_probs_v6.npz")
    p_blend = d["p_test_blend"]
    y_test = d["y_test"]
    eval_v6 = json.loads((EXP_DIR / "eval_v6_results.json").read_text())
    t_dr, t_ref, t_sev, t_pdr = eval_v6["hybrid_cfg"]
    y_pred = decode_hybrid(p_blend, t_dr, t_ref, t_sev, t_pdr)

    tdf = pd.read_csv(EXP_DIR / "cache_v6_320" / "test_all.csv")

    cm_all = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4])
    acc_all = float(accuracy_score(y_test, y_pred) * 100)
    qwk_all = float(cohen_kappa_score(y_test, y_pred, weights="quadratic"))
    rep_all = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True)

    y_ref_all = (y_test >= 2).astype(int)
    p_ref_all = p_blend[:, 2:].sum(axis=1)
    pr_ref_all = (y_pred >= 2).astype(int)
    ref_auc_all = float(roc_auc_score(y_ref_all, p_ref_all))
    ref_sens_all = float(recall_score(y_ref_all, pr_ref_all) * 100)
    ref_spec_all = float(recall_score(1 - y_ref_all, 1 - pr_ref_all) * 100)

    # Figure 1: Cross-Cohort Performance & V5->V6 Improvement
    plt.rcParams.update({"font.size": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    hyb = eval_v6["hybrid"]
    cohort_keys = ["aptos_test", "messidor2_test", "eyepacs_test", "ddr_test", "idrid_test", "test_all"]
    labels = ["APTOS\n(n=550)", "Messidor-2\n(n=262)", "EyePACS\n(n=354)", "DDR\n(n=3,131)", "IDRiD\n(n=103)", "All-5\n(n=4,400)"]
    accs = [hyb[k]["acc"] for k in cohort_keys]
    cov50 = [hyb[k]["cov50_acc"] for k in cohort_keys]
    ref_aucs = [hyb[k]["ref_auc"] * 100.0 for k in cohort_keys]

    x = np.arange(len(labels))
    w = 0.26
    ax1.bar(x - w, accs, width=w, color="#4f46e5", label="Accuracy (100% cov)")
    ax1.bar(x, cov50, width=w, color="#10b981", label="Accuracy (@50% cov)")
    ax1.bar(x + w, ref_aucs, width=w, color="#f59e0b", label="Referable AUC (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Percentage / Score (%)")
    ax1.set_title("(a) V6 3-Model Ensemble Cross-Cohort Results")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    comp_lbls = ["All-5\nAccuracy", "Moderate (S2)\nRecall", "DDR Cohort\nAccuracy", "Messidor-2\nAccuracy", "Referable DR\nSens. (S2+)"]
    old_v5 = [75.56, 58.9, 76.91, 70.99, 77.81]
    new_v6 = [hyb["test_all"]["acc"], hyb["test_all"]["recalls"][2], hyb["ddr_test"]["acc"], hyb["messidor2_test"]["acc"], hyb["test_all"]["ref_sens"]]
    x2 = np.arange(len(comp_lbls))
    b1 = ax2.bar(x2 - 0.18, old_v5, width=0.35, color="#94a3b8", label="V5 (Confounded DDR, Dual 288px)")
    b2 = ax2.bar(x2 + 0.18, new_v6, width=0.35, color="#0ea5e9", label="V6 (Unbiased DDR + 3-Model Cal.)")
    for bar, val in zip(b2, new_v6):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#0369a1")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(comp_lbls, fontsize=8.3)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Accuracy Gains After Unbiased V6 Retraining")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v6_cohort_comparison.png", dpi=300)
    plt.close(fig)

    # Figure 2: 5x5 Confusion Matrix (n=4,400)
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
    ax.set_title(f"V6 5-Cohort Confusion Matrix (n={len(y_test):,} | Acc={acc_all:.2f}%, QWK={qwk_all:.4f})")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v6_confusion_5cohort.png", dpi=300)
    plt.close(fig)

    # Figure 3: Per-Class & Referable ROC Curves (n=4,400)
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
    ax.set_title(f"V6 One-vs-Rest & Referable ROC Curves (5 Cohorts, n={len(y_test):,})")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v6_roc_5cohort.png", dpi=300)
    plt.close(fig)

    # Figure 4: Selective Referral & ECE Drop
    ent = -np.sum(p_blend * np.log(p_blend + 1e-12), axis=1)
    order = np.argsort(ent)
    covs = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    acc_cov, qwk_cov = [], []
    for c in covs:
        k = max(20, int(c * len(order)))
        idx = order[:k]
        acc_cov.append(round(float(accuracy_score(y_test[idx], y_pred[idx]) * 100), 2))
        qwk_cov.append(round(float(cohen_kappa_score(y_test[idx], y_pred[idx], weights="quadratic")), 4))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    ax1.plot([int(c * 100) for c in covs], acc_cov, "o-", lw=2.2, color="#4f46e5", label="V6 5-Cohort Accuracy (%)")
    ax1.plot([int(c * 100) for c in covs], [q * 100 for q in qwk_cov], "s--", lw=2.2, color="#10b981", label="V6 5-Cohort QWK (×100)")
    ax1.set_xlabel("Automated Screening Coverage (%) — Least Doubtful First")
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Uncertainty-Gated Doctor Referral Gain (n=4,400)")
    ax1.set_ylim(78, 100)
    ax1.grid(alpha=0.35, linestyle="--")
    ax1.legend(loc="lower left", fontsize=8.5)

    ece_labels = [
        "Det. V2-S\n(4-Cohort)",
        "MC-TTA V2-S\n(4-Cohort)",
        "V6 DN-121\n(Single)",
        "V6 V2-S\n(Single)",
        "V6 CNX-T\n(Single)",
        "V6 3-Model\nCalibrated",
    ]
    ece_vals = [
        0.0782,
        0.0634,
        eval_v6["single_models"]["dn"]["ece"],
        eval_v6["single_models"]["v2s"]["ece"],
        eval_v6["single_models"]["cnx"]["ece"],
        eval_v6["argmax"]["test_all"]["ece"],
    ]
    bar_c = ["#94a3b8", "#64748b", "#38bdf8", "#0ea5e9", "#34d399", "#4f46e5"]
    ax2.bar(ece_labels, ece_vals, color=bar_c, width=0.55)
    for idx_b, val_b in enumerate(ece_vals):
        ax2.text(idx_b, val_b + 0.002, f"{val_b:.4f}", ha="center", fontsize=8.0, fontweight="bold")
    ax2.set_ylim(0, 0.090)
    ax2.set_ylabel("Expected Calibration Error (ECE, lower is better)")
    ax2.set_title("(b) Calibration Error Reduction to 0.0109 ECE")
    ax2.tick_params(axis="x", labelsize=7.4)
    ax2.grid(axis="y", alpha=0.35, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v6_deferral_calibration.png", dpi=300)
    plt.close(fig)

    # Figure 5: Live V6 4-Stage Qualitative Proof
    sample_specs = [
        ("Stage 0: No DR", SAMPLES_DIR / "sample_stage0_nodr.png"),
        ("Stage 2: Moderate", SAMPLES_DIR / "sample_stage2_moderate.png"),
        ("Stage 3: Severe", SAMPLES_DIR / "sample_stage3_severe.jpg"),
        ("Stage 4: PDR", SAMPLES_DIR / "sample_stage4_proliferative.png"),
    ]
    qual_rows = []
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 12.2))
    for r_i, (title_lbl, spath) in enumerate(sample_specs):
        resp = post_predict(spath)
        orig_rgb = b64_to_rgb(resp["original_resized_base64"])
        bg_rgb = b64_to_rgb(resp["bengraham_base64"])
        cam_rgb = b64_to_rgb(resp["heatmap_base64"])
        qual_rows.append({
            "input": title_lbl,
            "pred": resp["predictions"],
            "conf": resp["confidence_score"],
            "cum": resp["cumulative_stage_confidence"],
            "std": resp["clinical_uncertainty"],
            "ms": resp["telemetry"]["inference_ms"],
        })
        imgs = [
            (orig_rgb, f"{title_lbl}\n(Original Input)"),
            (bg_rgb, "Ben Graham Lesion View\n(Camera Normalized)"),
            (cam_rgb, f"Pred: {resp['predictions']} ({resp['confidence_score']:.1f}% ±{resp['clinical_uncertainty']:.1f}%)\nROI-Masked LayerCAM"),
        ]
        for c_i, (im_arr, sub_t) in enumerate(imgs):
            axes[r_i, c_i].imshow(im_arr)
            axes[r_i, c_i].set_title(sub_t, fontsize=8.8, pad=4)
            axes[r_i, c_i].axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v6_qualitative_4stage.png", dpi=260)
    plt.close(fig)

    out = {
        "all5_hybrid": {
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
        "qualitative_live": qual_rows,
    }
    (EXP_DIR / "paper_v6_metrics.json").write_text(json.dumps(out, indent=2))
    print("Generated all 5 V6 figures + paper_v6_metrics.json cleanly!", flush=True)
    print("Coverage curve:", out["all5_hybrid"]["coverage_curve"])
    for qr in qual_rows:
        print("  Live qual:", qr)


if __name__ == "__main__":
    main()
