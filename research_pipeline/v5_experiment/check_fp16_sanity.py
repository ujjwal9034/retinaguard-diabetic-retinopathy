"""Verify FP16 autocast stability with ordinal_hybrid_loss on Apple M2 MPS before full training."""
import sys
from pathlib import Path
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v5 import build_backbone, ordinal_hybrid_loss, RP_DIR

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Testing FP16 stability on:", dev)

for arch, ckpt in [
    ("efficientnet_v2_s", RP_DIR / "paper_outputs" / "EffNetV2S_4Cohort_Ordinal288_best.pth"),
    ("densenet121", RP_DIR / "paper_outputs" / "DenseNet121_3Cohort_CLAHE_best.pth"),
]:
    m = build_backbone(arch, ckpt_path=ckpt, device=dev)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-4, weight_decay=1e-4)
    x = torch.randn(16, 3, 288, 288, device=dev)
    y = torch.randint(0, 5, (16,), device=dev)
    losses = []
    t0 = time.perf_counter()
    for step in range(8):
        opt.zero_grad()
        with torch.autocast("mps", dtype=torch.float16, enabled=(dev.type == "mps")):
            logits = m(x)
        loss = ordinal_hybrid_loss(logits, y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt.step()
        losses.append(round(float(loss.item()), 4))
        assert torch.isfinite(loss) and torch.isfinite(grad_norm), f"Non-finite in {arch}: {loss}, {grad_norm}"
    if dev.type == "mps":
        torch.mps.synchronize()
    print(f"[PASS] {arch}: losses={losses} | 8 steps in {time.perf_counter()-t0:.2f}s")
    del m, opt, x, y
    if dev.type == "mps":
        torch.mps.empty_cache()
