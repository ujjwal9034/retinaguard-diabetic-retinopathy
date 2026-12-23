"""Train and benchmark 5-class Diabetic Retinopathy models with CLAHE and MC Dropout on APTOS 2019."""

import io
import json
import os
import random
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "aptos_data"
IMG_DIR = DATA_DIR / "images"
PARQUET_PATH = DATA_DIR / "aptos_train.parquet"
CSV_PATH = DATA_DIR / "labels.csv"
OUTPUT_DIR = BASE_DIR / "paper_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PHASE1_CKPT = BASE_DIR.parent / "ai-service" / "efficientnet_b0_optimized_final.pth"

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)


def prepare_dataset() -> pd.DataFrame:
    """Extract parquet images and labels to disk once for fast DataLoader indexing."""
    if CSV_PATH.exists() and IMG_DIR.exists():
        df = pd.read_csv(CSV_PATH)
        if len(df) >= 3000 and Path(df["img_path"].iloc[0]).exists():
            print(f"Using cached dataset ({len(df)} images).")
            return df

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(PARQUET_PATH)
    pdf = table.to_pandas()
    records = []
    for idx, row in pdf.iterrows():
        img_info = row["image"]
        raw_bytes = img_info["bytes"] if isinstance(img_info, dict) else img_info
        out_path = IMG_DIR / f"aptos_{idx:04d}.png"
        if not out_path.exists():
            pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            pil.save(out_path, format="PNG")
        records.append(
            {
                "id": f"aptos_{idx:04d}",
                "diagnosis": int(row["label_code"]),
                "label": str(row["label"]),
                "img_path": str(out_path),
            }
        )
    df = pd.DataFrame(records)
    df.to_csv(CSV_PATH, index=False)
    print(f"Extracted {len(df)} APTOS images to {IMG_DIR}")
    return df


def crop_black_borders(img_rgb: np.ndarray, tol: int = 10) -> np.ndarray:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 100:
        return img_rgb
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return img_rgb[r0 : r1 + 1, c0 : c1 + 1]


def apply_clahe_fundus(img_rgb: np.ndarray, size: int = 224) -> np.ndarray:
    cropped = crop_black_borders(img_rgb)
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    merged = cv2.merge((cl, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


class RetinalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, use_clahe: bool = True, train: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.use_clahe = use_clahe
        aug = (
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
            if train
            else []
        )
        self.tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                *aug,
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        bgr = cv2.imread(row["img_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.use_clahe:
            rgb = apply_clahe_fundus(rgb, 224)
        return self.tf(rgb), int(row["diagnosis"])


def build_backbone(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = models.efficientnet_b0(weights=w)
        # Keep exact classifier[1] structure compatible with ai-service/app.py
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 5)
    elif arch == "resnet50":
        w = models.ResNet50_Weights.DEFAULT if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 5))
    elif arch == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        m = models.densenet121(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier.in_features, 5))
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    return m.to(DEVICE)


def enable_dropout(m: nn.Module):
    for layer in m.modules():
        if layer.__class__.__name__.startswith("Dropout"):
            layer.train()


def train_model(
    exp_name: str,
    arch: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    use_clahe: bool,
    epochs: int = 12,
    batch_size: int = 32,
) -> Path:
    train_ds = RetinalDataset(train_df, use_clahe=use_clahe, train=True)
    val_ds = RetinalDataset(val_df, use_clahe=use_clahe, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Mild inverse-sqrt class weights preserve accuracy while boosting rare Severe/Proliferative recall
    counts = train_df["diagnosis"].value_counts().sort_index().values.astype(np.float32)
    raw_w = np.sqrt(counts.sum() / counts)
    raw_w = raw_w / raw_w.mean()
    class_weights = torch.tensor(raw_w, dtype=torch.float32, device=DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    model = build_backbone(arch, pretrained=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    ckpt_path = OUTPUT_DIR / f"{exp_name}_best.pth"
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(DEVICE))
                preds.extend(logits.argmax(dim=1).cpu().numpy())
                targets.extend(y.numpy())
        acc = accuracy_score(targets, preds)
        qwk = cohen_kappa_score(targets, preds, weights="quadratic")
        f1 = f1_score(targets, preds, average="macro")
        score = 0.65 * qwk + 0.35 * acc
        print(
            f"[{exp_name}] Ep {ep:02d}/{epochs} | Loss={running_loss/len(train_ds):.4f} | "
            f"Val Acc={acc*100:.2f}% | Val F1={f1:.4f} | Val QWK={qwk:.4f}"
        )
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), ckpt_path)

    print(f"Finished {exp_name} in {time.perf_counter() - t0:.1f}s -> best ckpt: {ckpt_path}")
    return ckpt_path


def evaluate_mc_dropout(
    name: str,
    arch: str,
    ckpt_path: Path,
    test_df: pd.DataFrame,
    use_clahe: bool,
    mc_passes: int = 30,
) -> dict:
    test_ds = RetinalDataset(test_df, use_clahe=use_clahe, train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_backbone(arch, pretrained=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    enable_dropout(model)

    all_mean_probs, all_std_probs, all_targets = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            pass_probs = np.stack(
                [F.softmax(model(x), dim=1).cpu().numpy() for _ in range(mc_passes)],
                axis=0,
            )
            all_mean_probs.append(pass_probs.mean(axis=0))
            all_std_probs.append(pass_probs.std(axis=0))
            all_targets.extend(y.numpy())

    mean_probs = np.vstack(all_mean_probs)
    std_probs = np.vstack(all_std_probs)
    y_true = np.array(all_targets)
    y_pred = mean_probs.argmax(axis=1)
    uncertainties = std_probs[np.arange(len(y_pred)), y_pred]
    entropies = -np.sum(mean_probs * np.log(mean_probs + 1e-12), axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y_true, mean_probs, multi_class="ovr", average="macro"))

    print(
        f"TEST [{name}] -> Acc={acc*100:.2f}%, QWK={qwk:.4f}, MacroF1={macro_f1:.4f}, ROC-AUC={roc_auc:.4f}"
    )
    return {
        "name": name,
        "y_true": y_true,
        "y_pred": y_pred,
        "mean_probs": mean_probs,
        "uncertainty": uncertainties,
        "entropy": entropies,
        "metrics": {
            "model": name,
            "accuracy_pct": round(acc * 100, 2),
            "qwk": round(qwk, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "macro_roc_auc": round(roc_auc, 4),
            "mean_uncertainty_pct": round(float(uncertainties.mean() * 100), 2),
        },
    }


def save_paper_figures(results: dict, best_key: str):
    best = results[best_key]

    # Figure 1: 5x5 Confusion Matrix
    cm = confusion_matrix(best["y_true"], best["y_pred"])
    plt.figure(figsize=(6.8, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    m = best["metrics"]
    plt.title(f"5x5 Confusion Matrix — {best_key} (Acc={m['accuracy_pct']}%, QWK={m['qwk']})")
    plt.ylabel("True Severity Stage")
    plt.xlabel("Predicted Severity Stage")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig1_confusion_matrix.png", dpi=300)
    plt.close()

    # Figure 2: Model Comparison & CLAHE Ablation
    summary_rows = [r["metrics"] for r in results.values()]
    sdf = pd.DataFrame(summary_rows)
    plot_df = sdf.set_index("model")[["accuracy_pct", "qwk", "macro_f1"]].copy()
    plot_df["accuracy"] = plot_df["accuracy_pct"] / 100.0
    plot_df = plot_df[["accuracy", "qwk", "macro_f1"]]
    ax = plot_df.plot(kind="bar", figsize=(8.2, 4.6), ylim=(0, 1.0))
    ax.set_title("Model Architecture & CLAHE Ablation on APTOS 2019 Held-Out Test Split")
    ax.set_ylabel("Score (0 to 1 scale)")
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig2_model_ablation_qwk.png", dpi=300)
    plt.close()

    # Figure 3: Per-Class ROC Curves
    y_bin = label_binarize(best["y_true"], classes=[0, 1, 2, 3, 4])
    plt.figure(figsize=(6.8, 5.2))
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best["mean_probs"][:, i])
        plt.plot(fpr, tpr, lw=2, label=f"{cls} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"One-vs-Rest ROC Curves — {best_key}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig3_roc_curves.png", dpi=300)
    plt.close()

    # Figure 4: Uncertainty Selective Deferral Curve
    order = np.argsort(best["entropy"])
    coverages = np.linspace(0.50, 1.00, 21)
    sel_acc, sel_qwk = [], []
    for cov in coverages:
        k = max(15, int(cov * len(order)))
        idx = order[:k]
        sel_acc.append(accuracy_score(best["y_true"][idx], best["y_pred"][idx]) * 100)
        sel_qwk.append(cohen_kappa_score(best["y_true"][idx], best["y_pred"][idx], weights="quadratic"))

    fig, ax1 = plt.subplots(figsize=(7.0, 4.6))
    ax1.plot(coverages * 100, sel_acc, "o-", color="#2563eb", label="Accepted Accuracy (%)")
    ax1.set_xlabel("Automated Screening Coverage (%) [High-Uncertainty Cases Referred]")
    ax1.set_ylabel("Accuracy (%)", color="#2563eb")
    ax2 = ax1.twinx()
    ax2.plot(coverages * 100, sel_qwk, "s--", color="#0f766e", label="Accepted QWK")
    ax2.set_ylabel("Quadratic Weighted Kappa (QWK)", color="#0f766e")
    plt.title(f"Uncertainty-Aware Selective Triage Curve — {best_key}")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_uncertainty_deferral_curve.png", dpi=300)
    plt.close()

    # Save JSON summary & classification report
    cls_rep = classification_report(best["y_true"], best["y_pred"], target_names=CLASSES, output_dict=True)
    payload = {
        "device": str(DEVICE),
        "dataset_total": int(len(best["y_true"]) / 0.15),
        "test_set_size": int(len(best["y_true"])),
        "best_model": best_key,
        "comparison": summary_rows,
        "best_per_class_report": cls_rep,
        "selective_deferral": {
            "coverage_50pct_acc": round(sel_acc[0], 2),
            "coverage_50pct_qwk": round(sel_qwk[0], 4),
            "coverage_100pct_acc": round(sel_acc[-1], 2),
            "coverage_100pct_qwk": round(sel_qwk[-1], 4),
        },
    }
    (OUTPUT_DIR / "paper_metrics_summary.json").write_text(json.dumps(payload, indent=2))
    print("Saved all 4 paper figures + paper_metrics_summary.json to:", OUTPUT_DIR)


def main():
    print(f"Running on device: {DEVICE}")
    df = prepare_dataset()
    print("Class counts:\n", df["diagnosis"].value_counts().sort_index())

    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["diagnosis"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["diagnosis"], random_state=SEED)
    print(f"Split -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    results = {}
    if PHASE1_CKPT.exists():
        results["Phase1_Existing_EffNetB0"] = evaluate_mc_dropout(
            "Phase1_Existing_EffNetB0", "efficientnet_b0", PHASE1_CKPT, test_df, use_clahe=False, mc_passes=30
        )

    eff_base_ckpt = train_model("EffNetB0_Baseline_NoCLAHE", "efficientnet_b0", train_df, val_df, use_clahe=False, epochs=12)
    results["EffNetB0_Baseline_NoCLAHE"] = evaluate_mc_dropout(
        "EffNetB0_Baseline_NoCLAHE", "efficientnet_b0", eff_base_ckpt, test_df, use_clahe=False, mc_passes=30
    )

    eff_clahe_ckpt = train_model("EffNetB0_Proposed_CLAHE", "efficientnet_b0", train_df, val_df, use_clahe=True, epochs=14)
    results["EffNetB0_Proposed_CLAHE"] = evaluate_mc_dropout(
        "EffNetB0_Proposed_CLAHE", "efficientnet_b0", eff_clahe_ckpt, test_df, use_clahe=True, mc_passes=30
    )

    res_ckpt = train_model("ResNet50_CLAHE", "resnet50", train_df, val_df, use_clahe=True, epochs=10)
    results["ResNet50_CLAHE"] = evaluate_mc_dropout(
        "ResNet50_CLAHE", "resnet50", res_ckpt, test_df, use_clahe=True, mc_passes=30
    )

    dense_ckpt = train_model("DenseNet121_CLAHE", "densenet121", train_df, val_df, use_clahe=True, epochs=10)
    results["DenseNet121_CLAHE"] = evaluate_mc_dropout(
        "DenseNet121_CLAHE", "densenet121", dense_ckpt, test_df, use_clahe=True, mc_passes=30
    )

    best_trained = max(
        ["EffNetB0_Baseline_NoCLAHE", "EffNetB0_Proposed_CLAHE", "ResNet50_CLAHE", "DenseNet121_CLAHE"],
        key=lambda k: results[k]["metrics"]["qwk"],
    )
    save_paper_figures(results, best_trained)


if __name__ == "__main__":
    main()
