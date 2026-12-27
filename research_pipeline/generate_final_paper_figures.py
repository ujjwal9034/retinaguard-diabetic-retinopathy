"""Evaluate deployed 4-Cohort EfficientNetV2-S calibration/confusion/ROC, live runtime T=1..50, and multi-stage ROI LayerCAM figures."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
V2S_CKPT = BASE_DIR / "paper_outputs" / "EffNetV2S_4Cohort_Ordinal288_best.pth"
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
INPUT_SIZE = 288
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def get_crop_box(img_rgb: np.ndarray, tol: int = 10) -> tuple[int, int, int, int]:
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 100:
        return 0, h, 0, w
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return int(r0), int(r1) + 1, int(c0), int(c1) + 1


def apply_clahe_fundus(img_rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    r0, r1, c0, c1 = get_crop_box(img_rgb)
    cropped = img_rgb[r0:r1, c0:c1]
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


class EvalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)
        self.tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        bgr = cv2.imread(row["img_path"])
        rgb = apply_clahe_fundus(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), INPUT_SIZE)
        return self.tf(rgb), int(row["diagnosis"])


def build_v2s(dev: torch.device) -> nn.Module:
    m = models.efficientnet_v2_s(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(m.classifier[1].in_features, 5),
    )
    m.load_state_dict(torch.load(V2S_CKPT, map_location=dev))
    return m.to(dev)


def enable_dropout(m: nn.Module):
    for layer in m.modules():
        if layer.__class__.__name__.startswith("Dropout"):
            layer.train()


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def evaluate_all4_details():
    aptos_df = pd.read_csv(BASE_DIR / "aptos_data" / "labels.csv")[["id", "diagnosis", "img_path"]]
    _, aptos_temp = train_test_split(aptos_df, test_size=0.30, stratify=aptos_df["diagnosis"], random_state=SEED)
    _, aptos_test = train_test_split(aptos_temp, test_size=0.50, stratify=aptos_temp["diagnosis"], random_state=SEED)

    idrid_test = pd.read_csv(BASE_DIR / "idrid_data" / "idrid_test_labels.csv")[["id", "diagnosis", "img_path"]]

    mess_df = pd.read_csv(BASE_DIR / "messidor2_data" / "labels.csv")[["id", "diagnosis", "img_path"]]
    _, mess_temp = train_test_split(mess_df, test_size=0.30, stratify=mess_df["diagnosis"], random_state=SEED)
    _, mess_test = train_test_split(mess_temp, test_size=0.50, stratify=mess_temp["diagnosis"], random_state=SEED)

    eye_df = pd.read_csv(BASE_DIR / "eyepacs_data" / "labels.csv")
    eye_test = eye_df[eye_df["split"] == "test"][["id", "diagnosis", "img_path"]]

    combined = pd.concat([aptos_test, idrid_test, mess_test, eye_test], ignore_index=True)
    loader = DataLoader(EvalDataset(combined), batch_size=24, shuffle=False, num_workers=0)

    model = build_v2s(DEVICE)
    # Deterministic single-pass ECE vs 2-view MC-TTA ECE
    model.eval()
    det_probs, mc_probs, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            det_probs.append(F.softmax(model(x), dim=1).cpu().numpy())
            targets.extend(y.numpy())

    enable_dropout(model)
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            x_flip = torch.flip(x, dims=[3])
            passes = [
                F.softmax(model(x_flip if p % 2 == 1 else x), dim=1).cpu().numpy()
                for p in range(30)
            ]
            mc_probs.append(np.stack(passes, axis=0).mean(axis=0))

    det_probs = np.vstack(det_probs)
    mc_probs = np.vstack(mc_probs)
    y_true = np.array(targets)
    y_pred = mc_probs.argmax(axis=1)
    entropies = -np.sum(mc_probs * np.log(mc_probs + 1e-12), axis=1)

    ece_det = compute_ece(det_probs, y_true)
    ece_mc = compute_ece(mc_probs, y_true)

    # Referable DR binary check (Stage >= 2)
    y_ref_true = (y_true >= 2).astype(int)
    y_ref_prob = mc_probs[:, 2:].sum(axis=1)
    y_ref_pred = (y_ref_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_ref_true, y_ref_pred).ravel()
    ref_sens = tp / max(1, tp + fn)
    ref_spec = tn / max(1, tn + fp)
    ref_auc = float(roc_auc_score(y_ref_true, y_ref_prob))

    cm = confusion_matrix(y_true, y_pred)
    rep = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    acc = float(accuracy_score(y_true, y_pred))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))

    # Figure: 5x5 Confusion Matrix (All-4 Combined Held-out Test n=1,269)
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_title(f"4-Cohort Test Confusion Matrix (n=1,269 | Acc={acc*100:.2f}%, QWK={qwk:.4f})")
    ax.set_ylabel("True DR Stage")
    ax.set_xlabel("Predicted DR Stage")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig_v2s_confusion.png", dpi=300)
    plt.close()

    # Figure: One-vs-Rest ROC Curves (All-4 Combined)
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3, 4])
    fig, ax = plt.subplots(figsize=(6.6, 5.1))
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], mc_probs[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{cls} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves — 4-Cohort EfficientNetV2-S (n=1,269)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig_v2s_roc.png", dpi=300)
    plt.close()

    # Figure: Selective Referral Curve (All-4 Combined)
    order = np.argsort(entropies)
    coverages = np.linspace(0.50, 1.00, 21)
    sel_acc, sel_qwk = [], []
    for cov in coverages:
        k = max(20, int(cov * len(order)))
        idx = order[:k]
        sel_acc.append(accuracy_score(y_true[idx], y_pred[idx]) * 100.0)
        sel_qwk.append(cohen_kappa_score(y_true[idx], y_pred[idx], weights="quadratic"))

    fig, ax1 = plt.subplots(figsize=(7.0, 4.6))
    l1 = ax1.plot(coverages * 100, sel_acc, "o-", color="#2563eb", label="Accuracy (%)")
    ax1.set_xlabel("Automated Coverage (%) [Borderline High-Entropy Cases Referred]")
    ax1.set_ylabel("Accuracy (%)", color="#2563eb")
    ax2 = ax1.twinx()
    l2 = ax2.plot(coverages * 100, sel_qwk, "s--", color="#0f766e", label="QWK")
    ax2.set_ylabel("Quadratic Weighted Kappa (QWK)", color="#0f766e")
    ax1.set_title("4-Cohort Selective Referral Curve — EfficientNetV2-S (n=1,269)")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.5)
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig_v2s_deferral.png", dpi=300)
    plt.close()

    return {
        "n_combined": int(len(y_true)),
        "accuracy_pct": round(acc * 100, 2),
        "qwk": round(qwk, 4),
        "ece_deterministic": round(ece_det, 4),
        "ece_mc_tta": round(ece_mc, 4),
        "referable_dr_sensitivity_pct": round(ref_sens * 100, 2),
        "referable_dr_specificity_pct": round(ref_spec * 100, 2),
        "referable_dr_roc_auc": round(ref_auc, 4),
        "cov50_acc_pct": round(sel_acc[0], 2),
        "cov50_qwk": round(sel_qwk[0], 4),
        "cov70_acc_pct": round(sel_acc[8], 2),
        "cov70_qwk": round(sel_qwk[8], 4),
        "per_class_report": rep,
    }


def benchmark_v2s_runtime():
    samples = [
        ("10_left.jpg", PROJECT_ROOT / "frontend" / "public" / "samples" / "10_left.jpg"),
        ("10_left.png", PROJECT_ROOT / "frontend" / "public" / "samples" / "10_left.png"),
    ]
    tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    rows = []
    for dev_name, dev in [("CPU", torch.device("cpu")), ("MPS", torch.device("mps"))]:
        model = build_v2s(dev)
        cam = LayerCAM(model=model, target_layers=[model.features[-4], model.features[-3], model.features[-2], model.features[-1]])

        # Warmup
        warm_x = torch.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), device=dev)
        _ = model(warm_x)
        _ = cam(input_tensor=warm_x, targets=[ClassifierOutputTarget(0)])
        if dev_name == "MPS":
            torch.mps.synchronize()

        for fname, fpath in samples:
            raw_rgb = np.array(Image.open(fpath).convert("RGB"), dtype=np.uint8)
            clahe_rgb = apply_clahe_fundus(raw_rgb, INPUT_SIZE)
            inp = tf(Image.fromarray(clahe_rgb)).unsqueeze(0).to(dev)
            inp_flip = torch.flip(inp, dims=[3])

            pass_list = [1, 10, 20, 30, 50] if dev_name == "MPS" or fname == "10_left.jpg" else [30]
            for T in pass_list:
                torch.manual_seed(SEED)
                model.eval()
                enable_dropout(model)
                t0 = time.perf_counter()
                preds = []
                with torch.no_grad():
                    for i in range(T):
                        v = inp_flip if (T > 1 and i % 2 == 1) else inp
                        preds.append(F.softmax(model(v), dim=1).cpu().numpy())
                if dev_name == "MPS":
                    torch.mps.synchronize()
                mc_ms = (time.perf_counter() - t0) * 1000.0
                mat = np.vstack(preds)
                cls_idx = int(np.argmax(mat.mean(axis=0)))
                conf = float(mat.mean(axis=0)[cls_idx] * 100.0)
                std = float(mat.std(axis=0)[cls_idx] * 100.0)

                t1 = time.perf_counter()
                _ = cam(input_tensor=inp, targets=[ClassifierOutputTarget(cls_idx)])
                if dev_name == "MPS":
                    torch.mps.synchronize()
                cam_ms = (time.perf_counter() - t1) * 1000.0
                rows.append({
                    "device": dev_name,
                    "image": fname,
                    "T": T,
                    "pred_class": CLASSES[cls_idx],
                    "mean_pct": round(conf, 2),
                    "std_pct": round(std, 2),
                    "mc_ms": round(mc_ms, 1),
                    "cam_ms": round(cam_ms, 1),
                    "total_ms": round(mc_ms + cam_ms, 1),
                })

    df = pd.DataFrame(rows)
    mps_jpg = df[(df["device"] == "MPS") & (df["image"] == "10_left.jpg")]
    mps_png = df[(df["device"] == "MPS") & (df["image"] == "10_left.png")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax1.plot(mps_jpg["T"], mps_jpg["total_ms"], "o-", label="Compressed JPEG (10_left.jpg)")
    ax1.plot(mps_png["T"], mps_png["total_ms"], "s--", label="Lossless PNG (10_left.png)")
    ax1.axvline(30, color="gray", linestyle=":", label="Deployed T=30")
    ax1.set_title("(a) Apple M2 MPS Latency vs. MC Passes")
    ax1.set_xlabel("MC-TTA Passes (T)")
    ax1.set_ylabel("Total Latency (ms)")
    ax1.grid(alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.errorbar(mps_png["T"], mps_png["mean_pct"], yerr=mps_png["std_pct"], fmt="s--", capsize=4, label="Lossless PNG (43.2 KB)")
    ax2.errorbar(mps_jpg["T"], mps_jpg["mean_pct"], yerr=mps_jpg["std_pct"], fmt="o-", capsize=4, label="Compressed JPEG (6.3 KB)")
    ax2.set_title("(b) Compression Sensitivity (Mean ± Std)")
    ax2.set_xlabel("MC-TTA Passes (T)")
    ax2.set_ylabel("Class-0 Confidence (%)")
    ax2.set_ylim(75, 100)
    ax2.grid(alpha=0.35)
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig_v2s_runtime.png", dpi=300)
    plt.close()
    return rows


def generate_multistage_layercam():
    dev = torch.device("mps")
    model = build_v2s(dev)
    cam = LayerCAM(model=model, target_layers=[model.features[-4], model.features[-3], model.features[-2], model.features[-1]])
    tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    items = [
        ("Stage 0: No DR", PROJECT_ROOT / "frontend" / "public" / "samples" / "sample_stage0_nodr.png"),
        ("Stage 2: Moderate DR", PROJECT_ROOT / "frontend" / "public" / "samples" / "sample_stage2_moderate.png"),
        ("Stage 4: Proliferative DR", PROJECT_ROOT / "frontend" / "public" / "samples" / "sample_stage4_proliferative.png"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.1))
    stage_outputs = []
    for col, (title_lbl, path) in enumerate(items):
        img_pil = Image.open(path).convert("RGB")
        raw_rgb = np.array(img_pil, dtype=np.uint8)
        orig_h, orig_w = raw_rgb.shape[:2]
        r0, r1, c0, c1 = get_crop_box(raw_rgb)
        clahe_rgb = apply_clahe_fundus(raw_rgb, INPUT_SIZE)
        inp = tf(Image.fromarray(clahe_rgb)).unsqueeze(0).to(dev)
        inp_flip = torch.flip(inp, dims=[3])

        model.eval()
        enable_dropout(model)
        with torch.no_grad():
            mat = np.vstack([F.softmax(model(inp_flip if p % 2 == 1 else inp), dim=1).cpu().numpy() for p in range(30)])
        cls_idx = int(np.argmax(mat.mean(axis=0)))
        conf = float(mat.mean(axis=0)[cls_idx] * 100.0)
        std = float(mat.std(axis=0)[cls_idx] * 100.0)

        gcam = cam(input_tensor=inp, targets=[ClassifierOutputTarget(cls_idx)])[0, :]
        disp_w, disp_h = max(INPUT_SIZE, orig_w), max(INPUT_SIZE, orig_h)
        disp_u8 = np.array(img_pil.resize((disp_w, disp_h), Image.Resampling.LANCZOS), dtype=np.uint8)
        dr0 = int(round(r0 * disp_h / orig_h)); dr1 = max(dr0 + 1, min(disp_h, int(round(r1 * disp_h / orig_h))))
        dc0 = int(round(c0 * disp_w / orig_w)); dc1 = max(dc0 + 1, min(disp_w, int(round(c1 * disp_w / orig_w))))

        gray_disp = cv2.cvtColor(disp_u8, cv2.COLOR_RGB2GRAY)
        roi = (gray_disp > 14).astype(np.uint8)
        k = max(5, int(min(disp_w, disp_h) * 0.03) | 1)
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        roi_eroded = cv2.erode(roi, np.ones((k, k), np.uint8))
        if roi_eroded.sum() < 200:
            roi_eroded = roi
        roi_soft = cv2.GaussianBlur(roi_eroded.astype(np.float32), (11, 11), 0)

        full_cam = np.zeros((disp_h, disp_w), dtype=np.float32)
        patch = cv2.resize(gcam, (dc1 - dc0, dr1 - dr0), interpolation=cv2.INTER_CUBIC)
        full_cam[dr0:dr1, dc0:dc1] = np.clip(patch, 0.0, 1.0)
        full_cam = cv2.GaussianBlur(full_cam, (9, 9), 0) * roi_soft
        inside = full_cam[roi_eroded > 0]
        if len(inside) > 0 and inside.max() > 1e-6:
            full_cam = np.clip(full_cam / max(float(np.percentile(inside, 99.5)), 1e-6), 0.0, 1.0) * roi_soft

        heat_rgb = cv2.cvtColor(cv2.applyColorMap((full_cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB).astype(np.float32)
        alpha = (np.clip((full_cam - 0.20) / 0.80, 0.0, 1.0) ** 1.2) * 0.65
        vis = np.clip(disp_u8.astype(np.float32) * (1.0 - alpha[..., None]) + heat_rgb * alpha[..., None], 0, 255).astype(np.uint8)

        axes[0, col].imshow(disp_u8)
        axes[0, col].set_title(f"{title_lbl}\n(Original Input)", fontsize=9.5, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(vis)
        axes[1, col].set_title(f"Pred: {CLASSES[cls_idx]} ({conf:.1f}% ± {std:.1f}%)", fontsize=9.5)
        axes[1, col].axis("off")
        stage_outputs.append({"input": title_lbl, "pred": CLASSES[cls_idx], "conf": round(conf, 2), "std": round(std, 2)})

    fig.suptitle("ROI-Masked Multi-Scale LayerCAM Across Disease Severity Stages (EfficientNetV2-S, 288×288)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig_layercam_stages.png", dpi=300)
    plt.close()
    return stage_outputs


def main():
    print("Evaluating V2-S 4-cohort details on", DEVICE, flush=True)
    eval_stats = evaluate_all4_details()
    print("Evaluating runtime T=1..50...", flush=True)
    runtime_rows = benchmark_v2s_runtime()
    print("Generating multi-stage LayerCAM figure...", flush=True)
    stage_outputs = generate_multistage_layercam()

    out = {
        "eval_all4": eval_stats,
        "runtime": runtime_rows,
        "layercam_stages": stage_outputs,
    }
    (BASE_DIR / "paper_outputs" / "paper_v2s_extra_metrics.json").write_text(json.dumps(out, indent=2))
    print("DONE! Saved figures & paper_v2s_extra_metrics.json", flush=True)


if __name__ == "__main__":
    main()
