"""Train unbiased, rim-cleaned RetinaGuard V6 heterogeneous ensemble on Apple M2 MPS."""
from __future__ import annotations

import argparse
import copy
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
from common_v6 import (
    CACHE_DIR,
    EXP_DIR,
    RP_DIR,
    MultiCohortV6Dataset,
    build_backbone_v6,
    build_v6_sampler,
    compute_metrics,
    ordinal_v6_loss,
    seed_everything,
)

CKPT_DIR = EXP_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.996):
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(b.data)


def evaluate_2view(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Fast deterministic 2-view eval() TTA (orig + hflip) inside epoch loop."""
    model.eval()
    probs_all, y_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            x_h = torch.flip(x, dims=[3])
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type in ("mps", "cuda"))):
                p = 0.5 * (F.softmax(model(x).float(), dim=1) + F.softmax(model(x_h).float(), dim=1))
            probs_all.append(p.cpu().numpy())
            y_all.extend(y.numpy())
    return np.vstack(probs_all), np.array(y_all)


def save_ckpt_clean(model: torch.nn.Module, path: Path, half: bool = False):
    sd = model.state_dict()
    if half:
        sd = {k: (v.half().cpu() if torch.is_floating_point(v) else v.cpu()) for k, v in sd.items()}
    else:
        sd = {k: v.cpu() for k, v in sd.items()}
    torch.save(sd, path)


def train_model(
    tag: str,
    arch: str,
    prep_mode: str,
    img_size: int,
    epochs: int,
    samples_per_epoch: int,
    lr: float,
    init_ckpt: Path | None,
    save_half: bool = False,
):
    seed_everything(42)
    train_df = pd.read_csv(CACHE_DIR / "train.csv")
    val_df = pd.read_csv(CACHE_DIR / "val.csv")
    print(f"\n=== Training {tag} ({arch}, prep={prep_mode}, {img_size}px, bs=24) on {DEVICE} ===", flush=True)

    train_ds = MultiCohortV6Dataset(train_df, mode=prep_mode, img_size=img_size, train=True)
    val_ds = MultiCohortV6Dataset(val_df, mode=prep_mode, img_size=img_size, train=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

    model = build_backbone_v6(arch, ckpt_path=init_ckpt, pretrained=(init_ckpt is None), device=DEVICE)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    def lr_lambda(ep: int) -> float:
        if ep == 0:
            return 0.5
        prog = (ep - 1) / max(1, epochs - 1)
        return max(0.03, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_ckpt = CKPT_DIR / f"{tag}_best.pth"
    last_ckpt = CKPT_DIR / f"{tag}_last.pth"
    log_path = CKPT_DIR / f"{tag}_history.json"
    history = []
    best_score = -1.0

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        sampler = build_v6_sampler(train_df, samples_per_epoch=samples_per_epoch)
        train_loader = DataLoader(train_ds, batch_size=24, sampler=sampler, num_workers=2)
        model.train()
        running_loss = 0.0
        steps = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type in ("mps", "cuda"))):
                logits = model(x)
            loss = ordinal_v6_loss(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            update_ema(ema_model, model, decay=0.996 if steps > 20 else 0.90)
            running_loss += float(loss.item())
            steps += 1
            if steps % 100 == 0:
                print(
                    f"  [{tag}] Ep {ep}/{epochs} step {steps}/{len(train_loader)} loss={running_loss/steps:.4f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
        scheduler.step()

        val_probs_raw, val_y = evaluate_2view(model, val_loader)
        m_raw = compute_metrics(val_y, val_probs_raw)
        s_raw = 0.50 * m_raw["qwk"] + 0.30 * m_raw["macro_f1"] + 0.20 * (m_raw["acc"] / 100.0)
        if ep >= max(3, epochs // 2):
            val_probs_ema, _ = evaluate_2view(ema_model, val_loader)
            m_ema = compute_metrics(val_y, val_probs_ema)
            s_ema = 0.50 * m_ema["qwk"] + 0.30 * m_ema["macro_f1"] + 0.20 * (m_ema["acc"] / 100.0)
            use_ema = s_ema >= s_raw
            m, sc_used = (m_ema, s_ema) if use_ema else (m_raw, s_raw)
        else:
            use_ema = False
            m, sc_used = m_raw, s_raw
        winner_model = ema_model if use_ema else model

        dt = time.perf_counter() - t0
        row = {
            "epoch": ep,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "loss": round(running_loss / max(1, steps), 4),
            "used_ema": use_ema,
            "val_acc": m["acc"],
            "val_qwk": m["qwk"],
            "val_f1": m["macro_f1"],
            "val_ref_auc": m["ref_auc"],
            "val_recalls": m["recalls"],
            "score": round(sc_used, 4),
            "sec": round(dt, 1),
        }
        history.append(row)
        save_ckpt_clean(winner_model, last_ckpt, half=save_half)
        mark = ""
        if sc_used > best_score:
            best_score = sc_used
            save_ckpt_clean(winner_model, best_ckpt, half=save_half)
            mark = " *BEST*"
        log_path.write_text(json.dumps(history, indent=2))
        print(
            f"[{tag}] Ep {ep}/{epochs} ({dt/60:.1f}m) loss={row['loss']:.3f} ({'EMA' if use_ema else 'RAW'}) | "
            f"Val Acc={m['acc']}% QWK={m['qwk']} F1={m['macro_f1']} RefAUC={m['ref_auc']} "
            f"Recalls={m['recalls']}{mark}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["v2s_clahe_320", "convnext_bg_288", "densenet_bg_320"], required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--samples", type=int, default=9600)
    args = parser.parse_args()

    if args.model == "v2s_clahe_320":
        init = RP_DIR / "paper_outputs" / "EffNetV2S_4Cohort_Ordinal288_best.pth"
        train_model("v6_v2s_clahe_320", "efficientnet_v2_s", "clahe", 320, args.epochs, args.samples, lr=1.2e-4, init_ckpt=init, save_half=False)
    elif args.model == "convnext_bg_288":
        train_model("v6_convnext_bg_288", "convnext_tiny", "bengraham", 288, args.epochs, args.samples, lr=1.2e-4, init_ckpt=None, save_half=True)
    else:
        init = RP_DIR / "v5_experiment" / "checkpoints" / "densenet121_5cohort_bengraham_best.pth"
        train_model("v6_densenet_bg_320", "densenet121", "bengraham", 320, args.epochs, args.samples, lr=1.2e-4, init_ckpt=init, save_half=False)


if __name__ == "__main__":
    main()
