import asyncio
import base64
import hashlib
import io
import time
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, ImageOps
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# 1. Initialize FastAPI & Device
app = FastAPI(title="Diabetic Retinopathy Inference Microservice (V6 5-Cohort Heterogeneous Ensemble)")
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)
classes = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
MC_PASSES = 30
IMG_SIZE_CLAHE = 320
IMG_SIZE_CNX = 288
IMG_SIZE_DN = 320

# Val-calibrated ensemble blend, power temperature scaling & Hybrid Cumulative thresholds
W_V2S = 0.30
W_CNX = 0.35
W_DN = 0.35
POWER_ALPHA = 1.2771
HYBRID_THRESHOLDS = (0.52, 0.50, 0.55, 0.50)  # (t_dr, t_ref, t_sev, t_pdr)

BASE_DIR = Path(__file__).resolve().parent
V6_CKPT_DIR = BASE_DIR.parent / "research_pipeline" / "v6_experiment" / "checkpoints"


def resolve_ckpt(filename: str) -> Path:
    v6_path = V6_CKPT_DIR / filename
    return v6_path if v6_path.exists() else BASE_DIR / filename


V2S_WEIGHTS = resolve_ckpt("v6_v2s_clahe_320_best.pth")
CNX_WEIGHTS = resolve_ckpt("v6_convnext_bg_288_best.pth")
DN_WEIGHTS = resolve_ckpt("v6_densenet_bg_320_best.pth")

_mc_rng_lock = asyncio.Lock()


# 2. Preprocessing (Tight Crop + Camera-Agnostic 2.5% Rim Mask + Dual Contrast Views)
def get_crop_box(img_rgb: np.ndarray, tol: int = 12) -> tuple[int, int, int, int]:
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 200:
        return 0, h, 0, w
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return int(r0), int(r1) + 1, int(c0), int(c1) + 1


def clean_rim(resized_rgb: np.ndarray, tol: int = 12) -> np.ndarray:
    size = resized_rgb.shape[0]
    gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > tol).astype(np.uint8)
    k = max(5, int(size * 0.025) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    eroded = cv2.erode(mask, np.ones((k, k), np.uint8))
    out = resized_rgb.copy()
    if eroded.sum() > int(size * size * 0.25):
        out[eroded == 0] = 0
    return out


def apply_clahe_from_cleaned(cleaned_rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2GRAY)
    fg = gray > 8
    lab = cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    rgb = cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    if fg.sum() > int(cleaned_rgb.shape[0] * cleaned_rgb.shape[1] * 0.25):
        rgb[~fg] = 0
    return rgb


def apply_bengraham_from_cleaned(cleaned_rgb: np.ndarray) -> np.ndarray:
    size = cleaned_rgb.shape[0]
    sigma = max(6.0, size / 28.0)
    blur = cv2.GaussianBlur(cleaned_rgb, (0, 0), sigmaX=sigma)
    bg = np.clip(4.0 * cleaned_rgb.astype(np.float32) - 4.0 * blur.astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > 12).astype(np.uint8)
    k = max(5, int(size * 0.025) | 1)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    if mask.sum() > int(size * size * 0.20):
        bg[mask == 0] = 128
    return bg


inference_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_state_f32(ckpt_path: Path) -> dict:
    sd = torch.load(ckpt_path, map_location="cpu")
    return {k: (v.float() if torch.is_floating_point(v) else v) for k, v in sd.items()}


# 3. Load Heterogeneous 3-Architecture V6 Ensemble
print("Loading V6 5-cohort heterogeneous 3-model ensemble weights...")
v2s_model = models.efficientnet_v2_s(weights=None)
v2s_model.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),
    nn.Linear(v2s_model.classifier[1].in_features, 5),
)
v2s_model.load_state_dict(load_state_f32(V2S_WEIGHTS))
v2s_model.to(device).eval()

cnx_model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k_384", pretrained=False, num_classes=5, drop_rate=0.3)
cnx_model.load_state_dict(load_state_f32(CNX_WEIGHTS))
cnx_model.to(device).eval()

dn_model = models.densenet121(weights=None)
dn_model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(dn_model.classifier.in_features, 5),
)
dn_model.load_state_dict(load_state_f32(DN_WEIGHTS))
dn_model.to(device).eval()

TOTAL_PARAMS = (
    sum(p.numel() for p in v2s_model.parameters())
    + sum(p.numel() for p in cnx_model.parameters())
    + sum(p.numel() for p in dn_model.parameters())
)

# Multi-Scale LayerCAM attached to EfficientNetV2-S feature pyramid
target_layers = [v2s_model.features[-4], v2s_model.features[-3], v2s_model.features[-2], v2s_model.features[-1]]
cam = LayerCAM(model=v2s_model, target_layers=target_layers)


def set_dropout_only(m: nn.Module, enable: bool):
    m.eval()
    if enable:
        for layer in m.modules():
            if layer.__class__.__name__.startswith("Dropout"):
                layer.train()


def apply_power_scale(probs: np.ndarray, alpha: float = POWER_ALPHA) -> np.ndarray:
    p = np.power(np.clip(probs, 1e-8, 1.0), alpha)
    return p / p.sum(axis=-1, keepdims=True)


def decode_hybrid_ordinal(mean_probs: np.ndarray) -> int:
    """Val-calibrated hybrid cumulative safety decoder."""
    t_dr, t_ref, t_sev, t_pdr = HYBRID_THRESHOLDS
    pred = int(np.argmax(mean_probs))
    if pred == 0 and float(mean_probs[1:].sum()) >= t_dr:
        pred = 1
    if pred < 2 and float(mean_probs[2:].sum()) >= t_ref:
        pred = 2
    if pred < 3 and float(mean_probs[3:].sum()) >= t_sev:
        pred = 3
    if pred < 4 and float(mean_probs[4]) >= t_pdr:
        pred = 4
    return pred


def build_4view_batch(tensor_1x: torch.Tensor) -> torch.Tensor:
    xh = torch.flip(tensor_1x, [3])
    xv = torch.flip(tensor_1x, [2])
    xhv = torch.flip(xh, [2])
    return torch.cat([tensor_1x, xh, xv, xhv], dim=0)


def assess_fundus_quality(img_pil: Image.Image) -> dict:
    """Validate retinal fundus characteristics and compute image quality telemetry."""
    orig_w, orig_h = img_pil.size
    if orig_w < 100 or orig_h < 100:
        raise HTTPException(
            status_code=422,
            detail="Image resolution too low (<100px). Upload a valid retinal fundus scan.",
        )

    resized_u8 = np.array(img_pil.resize((224, 224)), dtype=np.uint8)
    gray = cv2.cvtColor(resized_u8, cv2.COLOR_RGB2GRAY)

    intensity_std = float(np.std(gray))
    if intensity_std < 8.0:
        raise HTTPException(
            status_code=422,
            detail="Rejected: Blank or uniform frame detected with no retinal structures.",
        )

    fg_mask = gray > 15
    fg_ratio = float(np.mean(fg_mask))
    if fg_ratio < 0.08:
        raise HTTPException(
            status_code=422,
            detail="Rejected: Image is nearly completely dark with no visible fundus region.",
        )

    fg_pixels = resized_u8[fg_mask]
    fg_mean_r = float(np.mean(fg_pixels[:, 0]))
    fg_mean_g = float(np.mean(fg_pixels[:, 1]))
    fg_mean_b = float(np.mean(fg_pixels[:, 2]))
    fg_luma = float(np.mean(gray[fg_mask]))
    warm_ratio = float(np.mean((fg_pixels[:, 0].astype(np.int16) - fg_pixels[:, 2].astype(np.int16)) > 10))

    corner_pixels = np.concatenate([
        gray[:25, :25].ravel(),
        gray[:25, -25:].ravel(),
        gray[-25:, :25].ravel(),
        gray[-25:, -25:].ravel(),
    ])
    corner_luma = float(np.mean(corner_pixels))

    if fg_mean_b > fg_mean_r + 5.0 or fg_mean_g > fg_mean_r + 12.0:
        raise HTTPException(
            status_code=422,
            detail="Rejected: Image color distribution does not match a retinal fundus photograph.",
        )
    if warm_ratio < 0.25 or (corner_luma > 150.0 and warm_ratio < 0.45):
        raise HTTPException(
            status_code=422,
            detail="Rejected: Non-retinal photograph detected. Please upload a retinal fundus image.",
        )

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    warnings = []
    if blur_score < 60.0:
        warnings.append(f"Low sharpness detected (blur score {round(blur_score, 1)}); recapture advised.")
    if fg_luma < 45.0:
        warnings.append("Low retinal illumination detected; darker regions may increase uncertainty.")
    if fg_luma > 215.0:
        warnings.append("High brightness/glare detected; overexposure may obscure subtle lesions.")

    return {
        "valid_fundus": True,
        "status": "Optimal" if not warnings else "Suboptimal",
        "blur_score": round(blur_score, 1),
        "mean_brightness": round(fg_luma, 1),
        "warm_fundus_ratio": round(warm_ratio * 100, 1),
        "resolution": f"{orig_w}x{orig_h}",
        "warnings": warnings,
    }


def build_triage_recommendation(severity_level: int, uncertainty: float, entropy: float) -> dict:
    """Compute next-step triage guidance from predicted stage and confidence spread."""
    if severity_level >= 3:
        return {
            "level": "urgent",
            "headline": "Urgent Eye Doctor Checkup Needed",
            "recommendation": (
                "High-stage diabetic retinopathy signs detected. "
                "Please visit an eye doctor quickly for a full checkup."
            ),
        }
    if uncertainty >= 5.0 or entropy >= 1.0:
        return {
            "level": "review",
            "headline": "Borderline Result — Doctor Review Advised",
            "recommendation": (
                "The AI saw mixed signs across nearby stages. "
                "Please have an eye doctor manually verify this scan."
            ),
        }
    if severity_level in (1, 2):
        return {
            "level": "review",
            "headline": "Book Follow-Up Eye Checkup",
            "recommendation": (
                "Early-to-moderate signs detected. Share this scan and heatmap "
                "with an eye doctor for confirmation and monitoring."
            ),
        }
    return {
        "level": "routine",
        "headline": "Low Risk — Normal Checkup",
        "recommendation": (
            "No major diabetic retinopathy signs detected. "
            "Continue regular yearly eye checkups and diabetes care."
        ),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_name": "V6 5-Cohort Heterogeneous Ensemble (EffNetV2-S + ConvNeXt-Tiny + DenseNet-121)",
        "weights_file": f"{V2S_WEIGHTS.name} + {CNX_WEIGHTS.name} + {DN_WEIGHTS.name}",
        "total_parameters": TOTAL_PARAMS,
        "classes": classes,
        "mc_passes": MC_PASSES,
        "input_resolution": "320x320 / 288x288",
        "gradcam_target_layer": "EffNetV2-S features[-4..-1] LayerCAM (ROI-Masked)",
        "device": str(device),
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    start_time = time.perf_counter()

    image_bytes = await image.read()
    try:
        img_pil = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    image_quality = assess_fundus_quality(img_pil)

    raw_rgb = np.array(img_pil, dtype=np.uint8)
    orig_h, orig_w = raw_rgb.shape[:2]
    r0, r1, c0, c1 = get_crop_box(raw_rgb, tol=12)
    cropped_roi = raw_rgb[r0:r1, c0:c1]

    cleaned_320 = clean_rim(cv2.resize(cropped_roi, (IMG_SIZE_CLAHE, IMG_SIZE_CLAHE), interpolation=cv2.INTER_AREA))
    cleaned_288 = clean_rim(cv2.resize(cropped_roi, (IMG_SIZE_CNX, IMG_SIZE_CNX), interpolation=cv2.INTER_AREA))

    clahe_320 = apply_clahe_from_cleaned(cleaned_320)
    bg_288 = apply_bengraham_from_cleaned(cleaned_288)
    bg_320 = apply_bengraham_from_cleaned(cleaned_320)

    c320_t = inference_transform(Image.fromarray(clahe_320)).unsqueeze(0).to(device)
    b288_t = inference_transform(Image.fromarray(bg_288)).unsqueeze(0).to(device)
    b320_t = inference_transform(Image.fromarray(bg_320)).unsqueeze(0).to(device)

    max_side = max(orig_w, orig_h)
    scale = min(1.0, 640.0 / float(max_side)) if max_side > 0 else 1.0
    disp_w = max(IMG_SIZE_CLAHE, int(round(orig_w * scale)))
    disp_h = max(IMG_SIZE_CLAHE, int(round(orig_h * scale)))
    disp_rgb_u8 = np.array(img_pil.resize((disp_w, disp_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    resized_pil = Image.fromarray(disp_rgb_u8)

    # --- 1. 100% Deterministic 4-View eval() Ensemble Classification (Zero dropout drift!) ---
    set_dropout_only(v2s_model, False)
    set_dropout_only(cnx_model, False)
    set_dropout_only(dn_model, False)

    with torch.no_grad():
        with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type in ("mps", "cuda"))):
            pv_4 = F.softmax(v2s_model(build_4view_batch(c320_t)).float(), dim=1).mean(0).cpu().numpy()
            pc_4 = F.softmax(cnx_model(build_4view_batch(b288_t)).float(), dim=1).mean(0).cpu().numpy()
            pd_4 = F.softmax(dn_model(build_4view_batch(b320_t)).float(), dim=1).mean(0).cpu().numpy()

    p_raw = W_V2S * pv_4 + W_CNX * pc_4 + W_DN * pd_4
    mean_probs = apply_power_scale(p_raw[None, :], POWER_ALPHA)[0]

    # --- 2. Image-Hash-Seeded Batched 30-Pass MC-TTA Epistemic Uncertainty (±σ) ---
    img_seed = int.from_bytes(hashlib.sha256(cleaned_320.tobytes()).digest()[:4], "big")
    half_n = MC_PASSES // 2
    async with _mc_rng_lock:
        torch.manual_seed(img_seed)
        if device.type == "mps":
            torch.mps.manual_seed(img_seed)
        elif device.type == "cuda":
            torch.cuda.manual_seed_all(img_seed)

        set_dropout_only(v2s_model, True)
        set_dropout_only(cnx_model, True)
        set_dropout_only(dn_model, True)

        with torch.no_grad():
            c_mc = torch.cat([c320_t.repeat(half_n, 1, 1, 1), torch.flip(c320_t, [3]).repeat(half_n, 1, 1, 1)], dim=0)
            b2_mc = torch.cat([b288_t.repeat(half_n, 1, 1, 1), torch.flip(b288_t, [3]).repeat(half_n, 1, 1, 1)], dim=0)
            b3_mc = torch.cat([b320_t.repeat(half_n, 1, 1, 1), torch.flip(b320_t, [3]).repeat(half_n, 1, 1, 1)], dim=0)
            with torch.autocast(device.type, dtype=torch.float16, enabled=(device.type in ("mps", "cuda"))):
                mc_v = F.softmax(v2s_model(c_mc).float(), dim=1).cpu().numpy()
                mc_c = F.softmax(cnx_model(b2_mc).float(), dim=1).cpu().numpy()
                mc_d = F.softmax(dn_model(b3_mc).float(), dim=1).cpu().numpy()

    mc_blend = apply_power_scale(W_V2S * mc_v + W_CNX * mc_c + W_DN * mc_d, POWER_ALPHA)
    std_probs = np.std(mc_blend, axis=0)

    argmax_idx = int(np.argmax(mean_probs))
    predictions_class_idx = decode_hybrid_ordinal(mean_probs)
    confidence = float(mean_probs[predictions_class_idx] * 100)
    cumulative_stage_conf = float(mean_probs[predictions_class_idx:].sum() * 100)
    escalated_from_split = bool(predictions_class_idx > argmax_idx)
    uncertainty = float(std_probs[predictions_class_idx] * 100)
    predictive_entropy = float(-np.sum(mean_probs * np.log(mean_probs + 1e-12)))

    class_probabilities = [
        {
            "label": cls,
            "severity_level": idx,
            "mean_confidence": round(float(mean_probs[idx] * 100), 2),
            "uncertainty": round(float(std_probs[idx] * 100), 2),
        }
        for idx, cls in enumerate(classes)
    ]

    # --- 3. Deterministic ROI-Masked LayerCAM Generation ---
    set_dropout_only(v2s_model, False)
    targets = [ClassifierOutputTarget(predictions_class_idx)]
    grayscale_cam = cam(input_tensor=c320_t, targets=targets)[0, :]

    dr0 = int(round(r0 * disp_h / orig_h))
    dr1 = max(dr0 + 1, min(disp_h, int(round(r1 * disp_h / orig_h))))
    dc0 = int(round(c0 * disp_w / orig_w))
    dc1 = max(dc0 + 1, min(disp_w, int(round(c1 * disp_w / orig_w))))

    gray_disp = cv2.cvtColor(disp_rgb_u8, cv2.COLOR_RGB2GRAY)
    roi = (gray_disp > 14).astype(np.uint8)
    k = max(5, int(min(disp_w, disp_h) * 0.03) | 1)
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    roi_eroded = cv2.erode(roi, np.ones((k, k), np.uint8))
    if roi_eroded.sum() < 200:
        roi_eroded = roi
    roi_soft = cv2.GaussianBlur(roi_eroded.astype(np.float32), (11, 11), 0)

    full_cam = np.zeros((disp_h, disp_w), dtype=np.float32)
    cam_patch = cv2.resize(grayscale_cam, (dc1 - dc0, dr1 - dr0), interpolation=cv2.INTER_CUBIC)
    full_cam[dr0:dr1, dc0:dc1] = np.clip(cam_patch, 0.0, 1.0)
    full_cam = cv2.GaussianBlur(full_cam, (9, 9), 0) * roi_soft

    inside_vals = full_cam[roi_eroded > 0]
    if len(inside_vals) > 0 and inside_vals.max() > 1e-6:
        hi = float(np.percentile(inside_vals, 99.5))
        full_cam = np.clip(full_cam / max(hi, 1e-6), 0.0, 1.0) * roi_soft

    heat_rgb = cv2.cvtColor(
        cv2.applyColorMap((full_cam * 255).astype(np.uint8), cv2.COLORMAP_TURBO),
        cv2.COLOR_BGR2RGB,
    ).astype(np.float32)
    alpha = (np.clip((full_cam - 0.20) / 0.80, 0.0, 1.0) ** 1.2) * 0.65
    alpha_3d = alpha[..., None]
    visualization = np.clip(
        disp_rgb_u8.astype(np.float32) * (1.0 - alpha_3d) + heat_rgb * alpha_3d,
        0,
        255,
    ).astype(np.uint8)

    buffered = io.BytesIO()
    Image.fromarray(visualization).save(buffered, format="JPEG", quality=92)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    orig_buffered = io.BytesIO()
    resized_pil.save(orig_buffered, format="JPEG", quality=92)
    orig_str = base64.b64encode(orig_buffered.getvalue()).decode("utf-8")

    # Pixel-aligned Ben Graham lesion contrast preview inside retinal disc
    bg_blur = cv2.GaussianBlur(disp_rgb_u8, (0, 0), sigmaX=max(5.0, disp_w / 28.0))
    bg_disp = np.clip(4.0 * disp_rgb_u8.astype(np.float32) - 4.0 * bg_blur.astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    bg_disp[roi_eroded == 0] = 0
    bg_buffered = io.BytesIO()
    Image.fromarray(bg_disp).save(bg_buffered, format="JPEG", quality=92)
    bg_str = base64.b64encode(bg_buffered.getvalue()).decode("utf-8")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
    triage = build_triage_recommendation(predictions_class_idx, uncertainty, predictive_entropy)

    return {
        "predictions": classes[predictions_class_idx],
        "severity_level": predictions_class_idx,
        "confidence_score": round(confidence, 2),
        "cumulative_stage_confidence": round(cumulative_stage_conf, 2),
        "escalated_from_split": escalated_from_split,
        "clinical_uncertainty": round(uncertainty, 2),
        "predictive_entropy": round(predictive_entropy, 4),
        "class_probabilities": class_probabilities,
        "triage": triage,
        "image_quality": image_quality,
        "original_resized_base64": f"data:image/jpeg;base64,{orig_str}",
        "bengraham_base64": f"data:image/jpeg;base64,{bg_str}",
        "heatmap_base64": f"data:image/jpeg;base64,{img_str}",
        "telemetry": {
            "model_name": "V6 5-Cohort Heterogeneous Ensemble (EffNetV2-S + ConvNeXt-Tiny + DenseNet-121)",
            "mc_passes": MC_PASSES,
            "input_resolution": "320x320 / 288x288",
            "gradcam_target_layer": "EffNetV2-S features[-4..-1] LayerCAM (ROI-Masked)",
            "device": str(device),
            "inference_ms": elapsed_ms,
        },
    }
