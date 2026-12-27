"""Shared 5-cohort dataset loaders, dual preprocessors (CLAHE & BenGraham), and ordinal losses."""
from __future__ import annotations

import io
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import models, transforms

SEED = 42
RP_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / "cache_crop320"
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def crop_black_borders_box(img_rgb: np.ndarray, tol: int = 10) -> tuple[int, int, int, int]:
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


def crop_black_borders(img_rgb: np.ndarray, tol: int = 10) -> np.ndarray:
    r0, r1, c0, c1 = crop_black_borders_box(img_rgb, tol=tol)
    return img_rgb[r0:r1, c0:c1]


def apply_clahe_fundus(img_rgb: np.ndarray, size: int = 288, already_cropped: bool = False) -> np.ndarray:
    src = img_rgb if already_cropped else crop_black_borders(img_rgb)
    resized = src if (src.shape[0] == size and src.shape[1] == size) else cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def apply_bengraham_fundus(img_rgb: np.ndarray, size: int = 288, already_cropped: bool = False) -> np.ndarray:
    """Camera-invariant local color contrast normalization with eroded circular mask to remove edge halo."""
    src = img_rgb if already_cropped else crop_black_borders(img_rgb)
    resized = src if (src.shape[0] == size and src.shape[1] == size) else cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA)
    sigma = max(5.0, size / 28.0)
    blur = cv2.GaussianBlur(resized, (0, 0), sigmaX=sigma)
    bg = np.clip(4.0 * resized.astype(np.float32) - 4.0 * blur.astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    # Neutralize outer black/rim edge (94% elliptical interior mask so lens margin doesn't flare)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    mask = (gray > 12).astype(np.uint8)
    k = max(5, int(size * 0.03) | 1)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    if mask.sum() > 200:
        bg[mask == 0] = 128
    return bg


def augment_realworld_degradation(img_rgb: np.ndarray) -> np.ndarray:
    """Simulate external squished 224px thumbnails and WhatsApp/JPEG recompression cleanly during training."""
    h, w = img_rgb.shape[:2]
    out = img_rgb
    # 1. Random aspect squish (e.g., 0.68..1.12 oval aspect distortion -> resize back)
    if random.random() < 0.35:
        scale_w = random.uniform(0.68, 1.08)
        scale_h = random.uniform(0.85, 1.08)
        tw, th = max(96, int(round(w * scale_w))), max(96, int(round(h * scale_h)))
        out = cv2.resize(out, (tw, th), interpolation=cv2.INTER_AREA)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    # 2. Random resolution downscale + JPEG compression
    if random.random() < 0.35:
        low_sz = random.choice([160, 192, 224, 256])
        tmp = cv2.resize(out, (low_sz, low_sz), interpolation=cv2.INTER_AREA)
        q = random.randint(45, 92)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(tmp, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out = cv2.resize(cv2.cvtColor(dec, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_LINEAR)
    return out


class MultiCohortRetinalDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        mode: str = "clahe",
        img_size: int = 288,
        train: bool = False,
        use_cache: bool = True,
    ):
        self.frame = frame.reset_index(drop=True)
        self.mode = mode
        self.img_size = img_size
        self.train = train
        self.use_cache = use_cache
        aug = (
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(30),
                transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.92, 1.08)),
                transforms.ColorJitter(brightness=0.14, contrast=0.14, saturation=0.08 if mode == "clahe" else 0.0),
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

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        p = row["cache_path"] if (self.use_cache and "cache_path" in row and Path(row["cache_path"]).exists()) else row["img_path"]
        already_cropped = (self.use_cache and "cache_path" in row and p == row["cache_path"])
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not already_cropped:
            rgb = crop_black_borders(rgb)
        if self.train:
            rgb = augment_realworld_degradation(rgb)
        if self.mode == "clahe":
            proc = apply_clahe_fundus(rgb, size=self.img_size, already_cropped=True)
        elif self.mode == "bengraham":
            proc = apply_bengraham_fundus(rgb, size=self.img_size, already_cropped=True)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        return self.tf(proc), int(row["diagnosis"])


def load_5cohort_splits(include_ddr: bool = True) -> dict[str, pd.DataFrame]:
    """Load leakage-free splits across APTOS, IDRiD, Messidor-2, EyePACS, and DDR."""
    aptos_df = pd.read_csv(RP_DIR / "aptos_data" / "labels.csv")[["id", "diagnosis", "img_path"]].copy()
    aptos_df["cohort"] = "aptos"
    aptos_tr, aptos_tmp = train_test_split(aptos_df, test_size=0.30, stratify=aptos_df["diagnosis"], random_state=SEED)
    aptos_va, aptos_te = train_test_split(aptos_tmp, test_size=0.50, stratify=aptos_tmp["diagnosis"], random_state=SEED)

    idrid_tr = pd.read_csv(RP_DIR / "idrid_data" / "idrid_train_labels.csv")[["id", "diagnosis", "img_path"]].copy()
    idrid_tr["cohort"] = "idrid"
    idrid_te = pd.read_csv(RP_DIR / "idrid_data" / "idrid_test_labels.csv")[["id", "diagnosis", "img_path"]].copy()
    idrid_te["cohort"] = "idrid"

    mess_df = pd.read_csv(RP_DIR / "messidor2_data" / "labels.csv")[["id", "diagnosis", "img_path"]].copy()
    mess_df["cohort"] = "messidor2"
    mess_tr, mess_tmp = train_test_split(mess_df, test_size=0.30, stratify=mess_df["diagnosis"], random_state=SEED)
    mess_va, mess_te = train_test_split(mess_tmp, test_size=0.50, stratify=mess_tmp["diagnosis"], random_state=SEED)

    eye_df = pd.read_csv(RP_DIR / "eyepacs_data" / "labels.csv").copy()
    eye_df["cohort"] = "eyepacs"
    eye_tr = eye_df[eye_df["split"] == "train"][["id", "diagnosis", "img_path", "cohort"]]
    eye_va = eye_df[eye_df["split"] == "val"][["id", "diagnosis", "img_path", "cohort"]]
    eye_te = eye_df[eye_df["split"] == "test"][["id", "diagnosis", "img_path", "cohort"]]

    trains = [aptos_tr, idrid_tr, mess_tr, eye_tr]
    vals = [aptos_va, mess_va, eye_va]
    tests_all = [aptos_te, idrid_te, mess_te, eye_te]

    splits = {
        "aptos_test": aptos_te.reset_index(drop=True),
        "idrid_test": idrid_te.reset_index(drop=True),
        "messidor2_test": mess_te.reset_index(drop=True),
        "eyepacs_test": eye_te.reset_index(drop=True),
        "test_4cohort": pd.concat([aptos_te, idrid_te, mess_te, eye_te], ignore_index=True),
    }

    if include_ddr and (RP_DIR / "ddr_data" / "labels.csv").exists():
        ddr_df = pd.read_csv(RP_DIR / "ddr_data" / "labels.csv").copy()
        ddr_df["cohort"] = "ddr"
        ddr_tr = ddr_df[ddr_df["split"] == "train"][["id", "diagnosis", "img_path", "cohort"]]
        ddr_va = ddr_df[ddr_df["split"] == "val"][["id", "diagnosis", "img_path", "cohort"]]
        ddr_te = ddr_df[ddr_df["split"] == "test"][["id", "diagnosis", "img_path", "cohort"]]
        trains.append(ddr_tr)
        if len(ddr_va) > 0:
            vals.append(ddr_va)
        if len(ddr_te) > 0:
            tests_all.append(ddr_te)
            splits["ddr_test"] = ddr_te.reset_index(drop=True)

    splits["train"] = pd.concat(trains, ignore_index=True)
    splits["val"] = pd.concat(vals, ignore_index=True)
    splits["test_all"] = pd.concat(tests_all, ignore_index=True)
    return splits


def build_balanced_sampler(train_df: pd.DataFrame, samples_per_epoch: int = 8000) -> WeightedRandomSampler:
    """Balance both DR stage (giving Severe & Mild strong representation) and hospital cohort."""
    cls_counts = train_df["diagnosis"].value_counts().to_dict()
    coh_counts = train_df["cohort"].value_counts().to_dict()
    weights = []
    for _, row in train_df.iterrows():
        cw = (1.0 / max(1, cls_counts[int(row["diagnosis"])])) ** 0.65
        hw = (1.0 / max(1, coh_counts[str(row["cohort"])])) ** 0.45
        # Extra slight boost on Severe (S3) and Mild (S1), which have highest clinical overlap
        boost = 1.25 if int(row["diagnosis"]) in (1, 3) else 1.0
        weights.append(cw * hw * boost)
    weights_t = torch.tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights_t, num_samples=samples_per_epoch, replacement=True)


def ordinal_hybrid_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Float32-safe hybrid loss: Label-Smoothed CE + 4 Cumulative Ordinal BCE + SmoothL1 Expected Grade."""
    logits_f = logits.float()
    probs = F.softmax(logits_f, dim=1)
    ce_loss = F.cross_entropy(logits_f, targets, label_smoothing=0.04)

    # Cumulative ordinal BCE: train P(y >= k) directly for k=1..4 so DR splits don't lose to S0!
    cum_losses = []
    for k in range(1, 5):
        p_ge_k = torch.clamp(probs[:, k:].sum(dim=1), min=1e-5, max=1.0 - 1e-5)
        y_ge_k = (targets >= k).float()
        cum_losses.append(F.binary_cross_entropy(p_ge_k, y_ge_k))
    cum_loss = torch.stack(cum_losses).mean()

    grades = torch.arange(5, dtype=torch.float32, device=logits_f.device).view(1, 5)
    exp_grade = torch.sum(probs * grades, dim=1)
    reg_loss = F.smooth_l1_loss(exp_grade, targets.float(), beta=0.5)
    return ce_loss + 0.60 * cum_loss + 0.30 * reg_loss


def build_backbone(arch: str, ckpt_path: Path | None = None, pretrained: bool = True, device: torch.device | None = None) -> nn.Module:
    if arch == "efficientnet_v2_s":
        w = models.EfficientNet_V2_S_Weights.DEFAULT if (pretrained and ckpt_path is None) else None
        m = models.efficientnet_v2_s(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3, inplace=True), nn.Linear(m.classifier[1].in_features, 5))
    elif arch == "densenet121":
        w = models.DenseNet121_Weights.DEFAULT if (pretrained and ckpt_path is None) else None
        m = models.densenet121(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.classifier.in_features, 5))
    elif arch == "efficientnet_b3":
        w = models.EfficientNet_B3_Weights.DEFAULT if (pretrained and ckpt_path is None) else None
        m = models.efficientnet_b3(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3, inplace=True), nn.Linear(m.classifier[1].in_features, 5))
    else:
        raise ValueError(arch)
    if ckpt_path is not None:
        m.load_state_dict(torch.load(ckpt_path, map_location=device or "cpu"))
    if device is not None:
        m = m.to(device)
    return m


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, pred_override: np.ndarray | None = None) -> dict:
    y_pred = pred_override if pred_override is not None else probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    recalls = [round(float(cm[i, i] / max(1, cm[i].sum()) * 100), 1) for i in range(5)]
    y_ref = (y_true >= 2).astype(int)
    p_ref = probs[:, 2:].sum(axis=1)
    try:
        macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        macro_auc = 0.0
    try:
        ref_auc = float(roc_auc_score(y_ref, p_ref))
    except Exception:
        ref_auc = 0.0
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "macro_auc": round(macro_auc, 4),
        "ref_auc": round(ref_auc, 4),
        "recalls": recalls,
        "cm": cm.tolist(),
    }
