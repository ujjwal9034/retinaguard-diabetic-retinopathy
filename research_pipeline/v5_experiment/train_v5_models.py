"""Train 5-cohort RetinaGuard V5 models in isolated temporary output directory on Apple M2 MPS."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v5 import (
    CACHE_DIR,
    EXP_DIR,
    RP_DIR,
    MultiCohortRetinalDataset,
    build_backbone,
    build_balanced_sampler,
    compute_metrics,
    ordinal_hybrid_loss,
    seed_everything,
)

CKPT_DIR = EXP_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def evaluate_fast(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, y_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type in ("mps", "cuda"))):
                logits = model(x)
                logits_f = model(torch.flip(x, dims=[3]))
            p = 0.5 * (F.softmax(logits.float(), dim=1) + F.softmax(logits_f.float(), dim=1))
            probs_all.append(p.cpu().numpy())
            y_all.extend(y.numpy())
    return np.vstack(probs_all), np.array(y_all)


def train_model(model_tag: str, arch: str, prep_mode: str, epochs: int, samples_per_epoch: int, lr: float, init_ckpt: Path | None):
    seed_everything(42)
    train_df = pd.read_csv(CACHE_DIR / "train.csv")
    val_df = pd.read_csv(CACHE_DIR / "val.csv")
    print(f"\n=== Training {model_tag} ({arch}, prep={prep_mode}) on {DEVICE} ===", flush=True)
    print("Train cohorts:\n", train_df.groupby(["cohort", "diagnosis"]).size().unstack(fill_value=0), flush=True)

    train_ds = MultiCohortRetinalDataset(train_df, mode=prep_mode, img_size=288, train=True, use_cache=True)
    val_ds = MultiCohortRetinalDataset(val_df, mode=prep_mode, img_size=288, train=False, use_cache=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_backbone(arch, ckpt_path=init_ckpt, pretrained=(init_ckpt is None), device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def lr_lambda(ep: int) -> float:
        if ep == 0:
            return 0.4
        prog = (ep - 1) / max(1, epochs - 1)
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_ckpt = CKPT_DIR / f"{model_tag}_best.pth"
    last_ckpt = CKPT_DIR / f"{model_tag}_last.pth"
    log_path = CKPT_DIR / f"{model_tag}_history.json"
    history = []
    best_score = -1.0

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        sampler = build_balanced_sampler(train_df, samples_per_epoch=samples_per_epoch)
        train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=0)
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type in ("mps", "cuda"))):
                logits = model(x)
            loss = ordinal_hybrid_loss(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
            if steps % 100 == 0:
                print(f"  [{model_tag}] Ep {ep}/{epochs} step {steps}/{len(train_loader)} loss={running_loss/steps:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        scheduler.step()

        val_probs, val_y = evaluate_fast(model, val_loader)
        m = compute_metrics(val_y, val_probs)
        score = 0.50 * m["qwk"] + 0.30 * m["macro_f1"] + 0.20 * (m["acc"] / 100.0)
        dt = time.perf_counter() - t0
        row = {
            "epoch": ep,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "loss": round(running_loss / max(1, steps), 4),
            "val_acc": m["acc"],
            "val_qwk": m["qwk"],
            "val_f1": m["macro_f1"],
            "val_ref_auc": m["ref_auc"],
            "val_recalls": m["recalls"],
            "score": round(score, 4),
            "sec": round(dt, 1),
        }
        history.append(row)
        torch.save(model.state_dict(), last_ckpt)
        mark = ""
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), best_ckpt)
            mark = " *BEST*"
        log_path.write_text(json.dumps(history, indent=2))
        print(
            f"[{model_tag}] Ep {ep}/{epochs} ({dt/60:.1f}m) loss={row['loss']:.3f} | "
            f"Val Acc={m['acc']}% QWK={m['qwk']} F1={m['macro_f1']} RefAUC={m['ref_auc']} "
            f"Recalls={m['recalls']}{mark}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["v2s_clahe", "densenet_bengraham"], required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--samples", type=int, default=6400)
    args = parser.parse_args()

    if args.model == "v2s_clahe":
        init = RP_DIR / "paper_outputs" / "EffNetV2S_4Cohort_Ordinal288_best.pth"
        train_model("v2s_5cohort_clahe", "efficientnet_v2_s", "clahe", args.epochs, args.samples, lr=1.2e-4, init_ckpt=init)
    else:
        train_model("densenet121_5cohort_bengraham", "densenet121", "bengraham", args.epochs, args.samples, lr=2.0e-4, init_ckpt=None)


if __name__ == "__main__":
    main()
