"""Zero-shot Messidor-2 external benchmark + 3-Cohort (APTOS + IDRiD + Messidor-2) Multi-Center Training."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
import seaborn as sns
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
APTOS_CSV = BASE_DIR / "aptos_data" / "labels.csv"
IDRID_TRAIN_CSV = BASE_DIR / "idrid_data" / "idrid_train_labels.csv"
IDRID_TEST_CSV = BASE_DIR / "idrid_data" / "idrid_test_labels.csv"
MESSIDOR_CSV = BASE_DIR / "messidor2_data" / "labels.csv"
OUTPUT_DIR = BASE_DIR / "paper_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)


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
    def __init__(self, frame: pd.DataFrame, train: bool = False):
        self.frame = frame.reset_index(drop=True)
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
        rgb = apply_clahe_fundus(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 224)
        return self.tf(rgb), int(row["diagnosis"])


def build_backbone(arch: str, init_ckpt: Path | None = None) -> nn.Module:
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None if init_ckpt else models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 5)
    elif arch == "densenet121":
        m = models.densenet121(weights=None if init_ckpt else models.DenseNet121_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier.in_features, 5))
    else:
        raise ValueError(arch)
    if init_ckpt is not None:
        m.load_state_dict(torch.load(init_ckpt, map_location=DEVICE))
    return m.to(DEVICE)


def enable_dropout(m: nn.Module):
    for layer in m.modules():
        if layer.__class__.__name__.startswith("Dropout"):
            layer.train()


def eval_mc(name: str, arch: str, ckpt: Path, frame: pd.DataFrame, mc_passes: int = 30) -> dict:
    ds = RetinalDataset(frame, train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model = build_backbone(arch, init_ckpt=ckpt)
    model.eval()
    enable_dropout(model)

    all_mean, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            probs = np.stack([F.softmax(model(x), dim=1).cpu().numpy() for _ in range(mc_passes)], axis=0)
            all_mean.append(probs.mean(axis=0))
            all_y.extend(y.numpy())

    mean_probs = np.vstack(all_mean)
    y_true = np.array(all_y)
    y_pred = mean_probs.argmax(axis=1)
    entropies = -np.sum(mean_probs * np.log(mean_probs + 1e-12), axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_true, mean_probs, multi_class="ovr", average="macro"))

    order = np.argsort(entropies)
    k50 = max(10, int(0.50 * len(order)))
    k70 = max(10, int(0.70 * len(order)))
    acc50 = float(accuracy_score(y_true[order[:k50]], y_pred[order[:k50]]))
    qwk50 = float(cohen_kappa_score(y_true[order[:k50]], y_pred[order[:k50]], weights="quadratic"))
    acc70 = float(accuracy_score(y_true[order[:k70]], y_pred[order[:k70]]))
    qwk70 = float(cohen_kappa_score(y_true[order[:k70]], y_pred[order[:k70]], weights="quadratic"))

    print(
        f"[{name}] n={len(y_true)} | Acc={acc*100:.2f}%, QWK={qwk:.4f}, F1={macro_f1:.4f}, AUC={roc_auc:.4f} | "
        f"@70%={acc70*100:.2f}% ({qwk70:.4f}) | @50%={acc50*100:.2f}% ({qwk50:.4f})"
    )
    return {
        "name": name,
        "n": int(len(y_true)),
        "accuracy_pct": round(acc * 100, 2),
        "qwk": round(qwk, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_roc_auc": round(roc_auc, 4),
        "cov70_acc_pct": round(acc70 * 100, 2),
        "cov70_qwk": round(qwk70, 4),
        "cov50_acc_pct": round(acc50 * 100, 2),
        "cov50_qwk": round(qwk50, 4),
    }


def train_3cohort(exp_name: str, arch: str, start_ckpt: Path, train_df: pd.DataFrame, val_df: pd.DataFrame, epochs: int = 8) -> Path:
    train_ds = RetinalDataset(train_df, train=True)
    val_ds = RetinalDataset(val_df, train=False)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    counts = train_df["diagnosis"].value_counts().sort_index().values.astype(np.float32)
    raw_w = np.sqrt(counts.sum() / counts)
    raw_w = raw_w / raw_w.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(raw_w, dtype=torch.float32, device=DEVICE), label_smoothing=0.05)

    model = build_backbone(arch, init_ckpt=start_ckpt)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    out_ckpt = OUTPUT_DIR / f"{exp_name}_best.pth"
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                preds.extend(model(x.to(DEVICE)).argmax(dim=1).cpu().numpy())
                targets.extend(y.numpy())
        acc = accuracy_score(targets, preds)
        qwk = cohen_kappa_score(targets, preds, weights="quadratic")
        score = 0.65 * qwk + 0.35 * acc
        print(f"[{exp_name}] Ep {ep}/{epochs} | Val Acc={acc*100:.2f}%, Val QWK={qwk:.4f}")
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), out_ckpt)
    return out_ckpt


def main():
    print("Running 3-Cohort Validation & Pooled Training on:", DEVICE)
    aptos_df = pd.read_csv(APTOS_CSV)[["id", "diagnosis", "img_path"]]
    aptos_train, aptos_temp = train_test_split(aptos_df, test_size=0.30, stratify=aptos_df["diagnosis"], random_state=SEED)
    aptos_val, aptos_test = train_test_split(aptos_temp, test_size=0.50, stratify=aptos_temp["diagnosis"], random_state=SEED)

    idrid_train = pd.read_csv(IDRID_TRAIN_CSV)[["id", "diagnosis", "img_path"]]
    idrid_test = pd.read_csv(IDRID_TEST_CSV)[["id", "diagnosis", "img_path"]]

    mess_df = pd.read_csv(MESSIDOR_CSV)[["id", "diagnosis", "img_path"]]
    mess_train, mess_temp = train_test_split(mess_df, test_size=0.30, stratify=mess_df["diagnosis"], random_state=SEED)
    mess_val, mess_test = train_test_split(mess_temp, test_size=0.50, stratify=mess_temp["diagnosis"], random_state=SEED)

    eff_2c = OUTPUT_DIR / "EffNetB0_MultiCohort_CLAHE_best.pth"
    dense_2c = OUTPUT_DIR / "DenseNet121_MultiCohort_CLAHE_best.pth"

    # 1. Zero-shot External Validation on ALL 1,744 Messidor-2 scans!
    rows = [
        eval_mc("ZeroShot_APTOS+IDRiD->Messidor2_EffNetB0", "efficientnet_b0", eff_2c, mess_df),
        eval_mc("ZeroShot_APTOS+IDRiD->Messidor2_DenseNet121", "densenet121", dense_2c, mess_df),
    ]

    # 2. 3-Cohort Pooled Training (APTOS Train + IDRiD Train + Messidor-2 Train)
    pooled_train = pd.concat([aptos_train, idrid_train, mess_train], ignore_index=True)
    pooled_val = pd.concat([aptos_val, mess_val], ignore_index=True)
    print(f"3-Cohort Pooled Sizes -> Train={len(pooled_train)}, Val={len(pooled_val)}")

    eff_3c = train_3cohort("EffNetB0_3Cohort_CLAHE", "efficientnet_b0", eff_2c, pooled_train, pooled_val, epochs=8)
    dense_3c = train_3cohort("DenseNet121_3Cohort_CLAHE", "densenet121", dense_2c, pooled_train, pooled_val, epochs=8)

    combined_test = pd.concat([aptos_test, idrid_test, mess_test], ignore_index=True)
    rows.extend([
        eval_mc("3Cohort_EffNetB0_APTOS_Test", "efficientnet_b0", eff_3c, aptos_test),
        eval_mc("3Cohort_EffNetB0_IDRiD_Test", "efficientnet_b0", eff_3c, idrid_test),
        eval_mc("3Cohort_EffNetB0_Messidor2_Test", "efficientnet_b0", eff_3c, mess_test),
        eval_mc("3Cohort_EffNetB0_All3Combined", "efficientnet_b0", eff_3c, combined_test),
        eval_mc("3Cohort_DenseNet121_APTOS_Test", "densenet121", dense_3c, aptos_test),
        eval_mc("3Cohort_DenseNet121_IDRiD_Test", "densenet121", dense_3c, idrid_test),
        eval_mc("3Cohort_DenseNet121_Messidor2_Test", "densenet121", dense_3c, mess_test),
        eval_mc("3Cohort_DenseNet121_All3Combined", "densenet121", dense_3c, combined_test),
    ])

    # Figure 6: 3-Cohort Cross-Center Generalization & Selective Deferral Gain
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    picks = [rows[0], rows[1], rows[4], rows[5], rows[8], rows[9]]
    labels = [
        "Zero-Shot\nMessidor2\n(EffNetB0)",
        "Zero-Shot\nMessidor2\n(DenseNet)",
        "3-Cohort\nMessidor2\n(EffNetB0)",
        "3-Cohort\nCombined\n(EffNetB0)",
        "3-Cohort\nMessidor2\n(DenseNet)",
        "3-Cohort\nCombined\n(DenseNet)",
    ]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, [p["accuracy_pct"] / 100.0 for p in picks], width=w, label="Accuracy (100% cov)")
    ax.bar(x, [p["qwk"] for p in picks], width=w, label="QWK (100% cov)")
    ax.bar(x + w, [p["cov50_acc_pct"] / 100.0 for p in picks], width=w, label="Accuracy (@50% Referral)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 1.05)
    ax.set_title("3-Cohort Multi-Center Validation (APTOS + IDRiD + Messidor-2) & Selective Referral")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig6_messidor2_3cohort.png", dpi=300)
    plt.close()

    (OUTPUT_DIR / "paper_3cohort_summary.json").write_text(json.dumps(rows, indent=2))
    print("Saved fig6_messidor2_3cohort.png and paper_3cohort_summary.json!")


if __name__ == "__main__":
    main()
