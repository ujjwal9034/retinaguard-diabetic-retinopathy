"""Cross-dataset external validation (APTOS -> IDRiD) and Multi-Cohort Pooled Training."""
from __future__ import annotations

import io
import json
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
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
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
IDRID_DIR = BASE_DIR / "idrid_data"
IDRID_IMG_DIR = IDRID_DIR / "images"
OUTPUT_DIR = BASE_DIR / "paper_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)


def extract_idrid() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_csv = IDRID_DIR / "idrid_train_labels.csv"
    test_csv = IDRID_DIR / "idrid_test_labels.csv"
    if train_csv.exists() and test_csv.exists():
        tr = pd.read_csv(train_csv)
        te = pd.read_csv(test_csv)
        if len(tr) > 300 and len(te) > 80 and Path(tr["img_path"].iloc[0]).exists():
            return tr, te

    IDRID_IMG_DIR.mkdir(parents=True, exist_ok=True)
    dfs = []
    for split, p_name in [("train", "idrid_train.parquet"), ("test", "idrid_test.parquet")]:
        tbl = pq.read_table(IDRID_DIR / p_name).to_pandas()
        recs = []
        for idx, row in tbl.iterrows():
            img_info = row["image"]
            raw_bytes = img_info["bytes"] if isinstance(img_info, dict) else img_info
            out_path = IDRID_IMG_DIR / f"idrid_{split}_{idx:04d}.jpg"
            if not out_path.exists():
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                # Resize large clinical scans cleanly (max side 512px) for fast disk/IO
                w, h = im.size
                scale = min(1.0, 512.0 / max(w, h))
                if scale < 1.0:
                    im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                im.save(out_path, format="JPEG", quality=95)
            recs.append(
                {
                    "id": f"idrid_{split}_{idx:04d}",
                    "diagnosis": int(row["label"]),
                    "img_path": str(out_path),
                }
            )
        sdf = pd.DataFrame(recs)
        sdf.to_csv(IDRID_DIR / f"idrid_{split}_labels.csv", index=False)
        dfs.append(sdf)
    print(f"Extracted IDRiD -> train={len(dfs[0])}, test={len(dfs[1])}")
    return dfs[0], dfs[1]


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


def eval_mc(name: str, arch: str, ckpt: Path, frame: pd.DataFrame, use_clahe: bool = True, mc_passes: int = 30) -> dict:
    ds = RetinalDataset(frame, use_clahe=use_clahe, train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model = build_backbone(arch, init_ckpt=ckpt)
    model.eval()
    enable_dropout(model)

    all_mean, all_std, all_y = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            probs = np.stack([F.softmax(model(x), dim=1).cpu().numpy() for _ in range(mc_passes)], axis=0)
            all_mean.append(probs.mean(axis=0))
            all_std.append(probs.std(axis=0))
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
    acc50 = float(accuracy_score(y_true[order[:k50]], y_pred[order[:k50]]))
    qwk50 = float(cohen_kappa_score(y_true[order[:k50]], y_pred[order[:k50]], weights="quadratic"))

    print(f"[{name}] n={len(y_true)} | Acc={acc*100:.2f}%, QWK={qwk:.4f}, F1={macro_f1:.4f}, AUC={roc_auc:.4f} | @50%Cov Acc={acc50*100:.2f}%, QWK={qwk50:.4f}")
    return {
        "name": name,
        "n": int(len(y_true)),
        "accuracy_pct": round(acc * 100, 2),
        "qwk": round(qwk, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_roc_auc": round(roc_auc, 4),
        "cov50_acc_pct": round(acc50 * 100, 2),
        "cov50_qwk": round(qwk50, 4),
        "y_true": y_true,
        "y_pred": y_pred,
        "entropies": entropies,
    }


def pooled_finetune(exp_name: str, arch: str, start_ckpt: Path, train_df: pd.DataFrame, val_df: pd.DataFrame, epochs: int = 8) -> Path:
    train_ds = RetinalDataset(train_df, use_clahe=True, train=True)
    val_ds = RetinalDataset(val_df, use_clahe=True, train=False)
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
    print("Running Cross-Dataset & Multi-Cohort Training on:", DEVICE)
    aptos_df = pd.read_csv(APTOS_CSV)
    aptos_train, aptos_temp = train_test_split(aptos_df, test_size=0.30, stratify=aptos_df["diagnosis"], random_state=SEED)
    aptos_val, aptos_test = train_test_split(aptos_temp, test_size=0.50, stratify=aptos_temp["diagnosis"], random_state=SEED)

    idrid_train, idrid_test = extract_idrid()
    idrid_full = pd.concat([idrid_train, idrid_test], ignore_index=True)

    eff_aptos_ckpt = OUTPUT_DIR / "EffNetB0_Proposed_CLAHE_best.pth"
    dense_aptos_ckpt = OUTPUT_DIR / "DenseNet121_CLAHE_best.pth"

    # 1. Zero-shot Cross-Dataset External Validation on IDRiD (516 scans)
    r_zeroshot_eff = eval_mc("ZeroShot_APTOS->IDRiD_EffNetB0", "efficientnet_b0", eff_aptos_ckpt, idrid_full, use_clahe=True)
    r_zeroshot_dense = eval_mc("ZeroShot_APTOS->IDRiD_DenseNet121", "densenet121", dense_aptos_ckpt, idrid_full, use_clahe=True)

    # 2. Multi-Cohort Pooled Fine-Tuning (APTOS Train + IDRiD Train)
    pooled_train = pd.concat([aptos_train[["id", "diagnosis", "img_path"]], idrid_train], ignore_index=True)
    pooled_eff_ckpt = pooled_finetune("EffNetB0_MultiCohort_CLAHE", "efficientnet_b0", eff_aptos_ckpt, pooled_train, aptos_val, epochs=8)
    pooled_dense_ckpt = pooled_finetune("DenseNet121_MultiCohort_CLAHE", "densenet121", dense_aptos_ckpt, pooled_train, aptos_val, epochs=8)

    # 3. Evaluate Pooled Models on BOTH APTOS Test (550) and IDRiD Test (103) + Combined (653)
    combined_test = pd.concat([aptos_test[["id", "diagnosis", "img_path"]], idrid_test], ignore_index=True)
    evals = [
        r_zeroshot_eff,
        r_zeroshot_dense,
        eval_mc("MultiCohort_EffNetB0_on_APTOS_Test", "efficientnet_b0", pooled_eff_ckpt, aptos_test, use_clahe=True),
        eval_mc("MultiCohort_EffNetB0_on_IDRiD_Test", "efficientnet_b0", pooled_eff_ckpt, idrid_test, use_clahe=True),
        eval_mc("MultiCohort_EffNetB0_on_Combined", "efficientnet_b0", pooled_eff_ckpt, combined_test, use_clahe=True),
        eval_mc("MultiCohort_DenseNet121_on_APTOS_Test", "densenet121", pooled_dense_ckpt, aptos_test, use_clahe=True),
        eval_mc("MultiCohort_DenseNet121_on_IDRiD_Test", "densenet121", pooled_dense_ckpt, idrid_test, use_clahe=True),
        eval_mc("MultiCohort_DenseNet121_on_Combined", "densenet121", pooled_dense_ckpt, combined_test, use_clahe=True),
    ]

    # Save Figure 5: Cross-Dataset Generalization Bar Chart + Selective Triage Gain
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    labels = ["Zero-Shot\nIDRiD (EffNetB0)", "Zero-Shot\nIDRiD (DenseNet)", "Pooled\nIDRiD Test (EffNetB0)", "Pooled\nAPTOS Test (EffNetB0)", "Pooled\nCombined (DenseNet)"]
    picks = [evals[0], evals[1], evals[3], evals[2], evals[7]]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, [p["accuracy_pct"] / 100.0 for p in picks], width=w, label="Accuracy (100% cov)")
    ax.bar(x, [p["qwk"] for p in picks], width=w, label="QWK (100% cov)")
    ax.bar(x + w, [p["cov50_acc_pct"] / 100.0 for p in picks], width=w, label="Accuracy (@50% Referral)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("Cross-Dataset Generalization (APTOS 2019 & IDRiD) + Uncertainty Referral Gain")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig5_cross_dataset_idrid.png", dpi=300)
    plt.close()

    # Clean JSON summary without numpy arrays
    clean_rows = [{k: v for k, v in r.items() if k not in ("y_true", "y_pred", "entropies")} for r in evals]
    (OUTPUT_DIR / "paper_cross_dataset_summary.json").write_text(json.dumps(clean_rows, indent=2))
    print("Saved fig5_cross_dataset_idrid.png and paper_cross_dataset_summary.json!")


if __name__ == "__main__":
    main()
