"""Zero-shot EyePACS benchmark + 4-Cohort (APTOS + IDRiD + Messidor-2 + EyePACS) EfficientNetV2-S (288px Ordinal + CLAHE) training."""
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
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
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
EYEPACS_CSV = BASE_DIR / "eyepacs_data" / "labels.csv"
OUTPUT_DIR = BASE_DIR / "paper_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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


def apply_clahe_fundus(img_rgb: np.ndarray, size: int = 288) -> np.ndarray:
    cropped = crop_black_borders(img_rgb)
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    merged = cv2.merge((cl, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


class RetinalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_size: int = 288, train: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.img_size = img_size
        aug = (
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(25),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            ]
            if train
            else []
        )
        self.tf = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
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
        rgb = apply_clahe_fundus(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.img_size)
        return self.tf(rgb), int(row["diagnosis"])


def build_model(arch: str, ckpt: Path | None = None) -> nn.Module:
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None if ckpt else models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 5)
    elif arch == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=None if ckpt else models.EfficientNet_V2_S_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3, inplace=True), nn.Linear(m.classifier[1].in_features, 5))
    else:
        raise ValueError(arch)
    if ckpt is not None:
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return m.to(DEVICE)


def enable_dropout(m: nn.Module):
    for layer in m.modules():
        if layer.__class__.__name__.startswith("Dropout"):
            layer.train()


def eval_mc(name: str, arch: str, ckpt: Path, frame: pd.DataFrame, img_size: int, mc_passes: int = 30, tta_flip: bool = False) -> dict:
    ds = RetinalDataset(frame, img_size=img_size, train=False)
    loader = DataLoader(ds, batch_size=32 if img_size <= 224 else 24, shuffle=False, num_workers=0)
    model = build_model(arch, ckpt=ckpt)
    model.eval()
    enable_dropout(model)

    all_mean, all_y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            x_flip = torch.flip(x, dims=[3]) if tta_flip else None
            pass_probs = []
            for p_idx in range(mc_passes):
                inp = x_flip if (tta_flip and p_idx % 2 == 1) else x
                pass_probs.append(F.softmax(model(inp), dim=1).cpu().numpy())
            probs = np.stack(pass_probs, axis=0)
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
        f"@70%={acc70*100:.2f}% ({qwk70:.4f}) | @50%={acc50*100:.2f}% ({qwk50:.4f})",
        flush=True,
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


def train_v2s_4cohort(train_df: pd.DataFrame, val_df: pd.DataFrame, epochs: int = 9) -> Path:
    train_ds = RetinalDataset(train_df, img_size=288, train=True)
    val_ds = RetinalDataset(val_df, img_size=288, train=False)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0)

    counts = train_df["diagnosis"].value_counts().sort_index().values.astype(np.float32)
    raw_w = np.sqrt(counts.sum() / counts)
    raw_w = raw_w / raw_w.mean()
    ce_fn = nn.CrossEntropyLoss(weight=torch.tensor(raw_w, dtype=torch.float32, device=DEVICE), label_smoothing=0.05)
    grades = torch.arange(5, dtype=torch.float32, device=DEVICE).view(1, 5)

    model = build_model("efficientnet_v2_s", ckpt=None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_score = -1.0
    out_ckpt = OUTPUT_DIR / "EffNetV2S_4Cohort_Ordinal288_best.pth"
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            exp_grade = torch.sum(probs * grades, dim=1)
            loss = ce_fn(logits, y) + 0.15 * F.mse_loss(exp_grade, y.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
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
        score = 0.60 * qwk + 0.40 * acc
        print(f"[EffNetV2S_4Cohort_288] Ep {ep}/{epochs} | Val Acc={acc*100:.2f}%, Val QWK={qwk:.4f}", flush=True)
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), out_ckpt)
    return out_ckpt


def main():
    print("Running 4-Cohort (APTOS+IDRiD+Messidor2+EyePACS) Evaluation & V2-S Training on:", DEVICE, flush=True)
    aptos_df = pd.read_csv(APTOS_CSV)[["id", "diagnosis", "img_path"]]
    aptos_train, aptos_temp = train_test_split(aptos_df, test_size=0.30, stratify=aptos_df["diagnosis"], random_state=SEED)
    aptos_val, aptos_test = train_test_split(aptos_temp, test_size=0.50, stratify=aptos_temp["diagnosis"], random_state=SEED)

    idrid_train = pd.read_csv(IDRID_TRAIN_CSV)[["id", "diagnosis", "img_path"]]
    idrid_test = pd.read_csv(IDRID_TEST_CSV)[["id", "diagnosis", "img_path"]]

    mess_df = pd.read_csv(MESSIDOR_CSV)[["id", "diagnosis", "img_path"]]
    mess_train, mess_temp = train_test_split(mess_df, test_size=0.30, stratify=mess_df["diagnosis"], random_state=SEED)
    mess_val, mess_test = train_test_split(mess_temp, test_size=0.50, stratify=mess_temp["diagnosis"], random_state=SEED)

    eye_df = pd.read_csv(EYEPACS_CSV)
    eye_train = eye_df[eye_df["split"] == "train"][["id", "diagnosis", "img_path"]]
    eye_val = eye_df[eye_df["split"] == "val"][["id", "diagnosis", "img_path"]]
    eye_test = eye_df[eye_df["split"] == "test"][["id", "diagnosis", "img_path"]]

    eff3_ckpt = OUTPUT_DIR / "EffNetB0_3Cohort_CLAHE_best.pth"

    # 1. Zero-shot check of 3-Cohort EffNetB0 on unseen EyePACS test split
    rows = [
        eval_mc("ZeroShot_3Cohort_EffNetB0->EyePACS_Test", "efficientnet_b0", eff3_ckpt, eye_test, 224),
    ]

    # 2. Train upgraded 288px Ordinal EfficientNetV2-S across ALL 4 cohorts
    pooled_train = pd.concat([aptos_train, idrid_train, mess_train, eye_train], ignore_index=True)
    pooled_val = pd.concat([aptos_val, mess_val, eye_val], ignore_index=True)
    print(f"4-Cohort Pooled Sizes -> Train={len(pooled_train)}, Val={len(pooled_val)}", flush=True)

    v2s_ckpt = train_v2s_4cohort(pooled_train, pooled_val, epochs=9)

    combined_4_test = pd.concat([aptos_test, idrid_test, mess_test, eye_test], ignore_index=True)
    rows.extend([
        eval_mc("4Cohort_EffNetV2S_APTOS_Test", "efficientnet_v2_s", v2s_ckpt, aptos_test, 288, tta_flip=True),
        eval_mc("4Cohort_EffNetV2S_IDRiD_Test", "efficientnet_v2_s", v2s_ckpt, idrid_test, 288, tta_flip=True),
        eval_mc("4Cohort_EffNetV2S_Messidor2_Test", "efficientnet_v2_s", v2s_ckpt, mess_test, 288, tta_flip=True),
        eval_mc("4Cohort_EffNetV2S_EyePACS_Test", "efficientnet_v2_s", v2s_ckpt, eye_test, 288, tta_flip=True),
        eval_mc("4Cohort_EffNetV2S_All4Combined", "efficientnet_v2_s", v2s_ckpt, combined_4_test, 288, tta_flip=True),
    ])

    # Figure 7: 4-Cohort Global Generalization & Improvement vs Zero-Shot EyePACS
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    picks = [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5]]
    labels = [
        "Zero-Shot\nEyePACS\n(EffNetB0)",
        "4-Cohort V2-S\nAPTOS\n(n=550)",
        "4-Cohort V2-S\nIDRiD\n(n=103)",
        "4-Cohort V2-S\nMessidor-2\n(n=262)",
        "4-Cohort V2-S\nEyePACS\n(n=354)",
        "4-Cohort V2-S\nAll-4 Combined\n(n=1269)",
    ]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, [p["accuracy_pct"] / 100.0 for p in picks], width=w, label="Accuracy (100% cov)")
    ax.bar(x, [p["qwk"] for p in picks], width=w, label="QWK (100% cov)")
    ax.bar(x + w, [p["cov50_acc_pct"] / 100.0 for p in picks], width=w, label="Accuracy (@50% Referral)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 1.05)
    ax.set_title("4-Cohort Cross-Continent Generalization (APTOS + IDRiD + Messidor-2 + EyePACS)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig7_eyepacs_4cohort.png", dpi=300)
    plt.close()

    (OUTPUT_DIR / "paper_4cohort_summary.json").write_text(json.dumps(rows, indent=2))
    print("Saved fig7_eyepacs_4cohort.png and paper_4cohort_summary.json!", flush=True)


if __name__ == "__main__":
    main()
