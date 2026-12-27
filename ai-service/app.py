import io
import time
import base64
from pathlib import Path
import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# 1. Initialize FastAPI
app = FastAPI(title="Diabetic Retinopathy Inference Microservice (V5 5-Cohort Ensemble)")
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)
classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative DR']
MC_PASSES = 30
INPUT_SIZE = 288
W_V2S = 0.55
W_DN = 0.45

BASE_DIR = Path(__file__).resolve().parent
V5_CKPT_DIR = BASE_DIR.parent / "research_pipeline" / "v5_experiment" / "checkpoints"
V2S_WEIGHTS = (
    V5_CKPT_DIR / "v2s_5cohort_clahe_best.pth"
    if (V5_CKPT_DIR / "v2s_5cohort_clahe_best.pth").exists()
    else BASE_DIR / "v2s_5cohort_clahe_best.pth"
)
DN_WEIGHTS = (
    V5_CKPT_DIR / "densenet121_5cohort_bengraham_best.pth"
    if (V5_CKPT_DIR / "densenet121_5cohort_bengraham_best.pth").exists()
    else BASE_DIR / "densenet121_5cohort_bengraham_best.pth"
)


# 2. Preprocessing (Single-resize Circular Crop + LAB-CLAHE & Ben Graham Normalization)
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


def apply_clahe_from_cropped(cropped_resized: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(cropped_resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def apply_bengraham_from_cropped(cropped_resized: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    sigma = max(5.0, size / 28.0)
    blur = cv2.GaussianBlur(cropped_resized, (0, 0), sigmaX=sigma)
    bg = np.clip(4.0 * cropped_resized.astype(np.float32) - 4.0 * blur.astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(cropped_resized, cv2.COLOR_RGB2GRAY)
    mask = (gray > 12).astype(np.uint8)
    k = max(5, int(size * 0.03) | 1)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    if mask.sum() > 200:
        bg[mask == 0] = 128
    return bg


inference_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Load Dual 5-Cohort Models (EfficientNetV2-S CLAHE + DenseNet-121 BenGraham)
print("Loading 5-cohort dual ensemble weights...")
v2s_model = models.efficientnet_v2_s(weights=None)
v2s_model.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),
    nn.Linear(v2s_model.classifier[1].in_features, 5),
)
v2s_model.load_state_dict(torch.load(V2S_WEIGHTS, map_location=device))
v2s_model.to(device).eval()

dn_model = models.densenet121(weights=None)
dn_model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(dn_model.classifier.in_features, 5),
)
dn_model.load_state_dict(torch.load(DN_WEIGHTS, map_location=device))
dn_model.to(device).eval()

TOTAL_PARAMS = sum(p.numel() for p in v2s_model.parameters()) + sum(p.numel() for p in dn_model.parameters())

# Multi-Scale LayerCAM attached to EfficientNetV2-S feature pyramid
target_layers = [v2s_model.features[-4], v2s_model.features[-3], v2s_model.features[-2], v2s_model.features[-1]]
cam = LayerCAM(model=v2s_model, target_layers=target_layers)


def enable_dropout(m: nn.Module):
    for layer in m.modules():
        if layer.__class__.__name__.startswith("Dropout"):
            layer.train()


def decode_hybrid_ordinal(mean_probs: np.ndarray) -> int:
    """Val-calibrated hybrid cumulative safety decoder to prevent multi-grade DR vote splitting."""
    pred = int(np.argmax(mean_probs))
    if pred == 0 and float(mean_probs[1:].sum()) >= 0.50:
        pred = 1
    if pred < 2 and float(mean_probs[2:].sum()) >= 0.45:
        pred = 2
    if pred < 3 and float(mean_probs[3:].sum()) >= 0.55:
        pred = 3
    if pred < 4 and float(mean_probs[4]) >= 0.40:
        pred = 4
    return pred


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
    """Compute simple next-step triage guidance from predicted stage and confidence spread."""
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
                "The AI confidence varied across repeated checks. "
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
        "model_name": "5-Cohort Dual Ensemble (EffNetV2-S CLAHE + DenseNet-121 BenGraham)",
        "weights_file": f"{V2S_WEIGHTS.name} + {DN_WEIGHTS.name}",
        "total_parameters": TOTAL_PARAMS,
        "classes": classes,
        "mc_passes": MC_PASSES,
        "input_resolution": f"{INPUT_SIZE}x{INPUT_SIZE}",
        "gradcam_target_layer": "EffNetV2-S features[-4..-1] LayerCAM (ROI-Masked)",
        "device": str(device),
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    start_time = time.perf_counter()

    image_bytes = await image.read()
    try:
        img_pil = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    image_quality = assess_fundus_quality(img_pil)

    raw_rgb = np.array(img_pil, dtype=np.uint8)
    orig_h, orig_w = raw_rgb.shape[:2]
    r0, r1, c0, c1 = get_crop_box(raw_rgb)
    cropped_resized = cv2.resize(raw_rgb[r0:r1, c0:c1], (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)

    clahe_rgb = apply_clahe_from_cropped(cropped_resized)
    bengraham_rgb = apply_bengraham_from_cropped(cropped_resized, size=INPUT_SIZE)

    c_tensor = inference_transform(Image.fromarray(clahe_rgb)).unsqueeze(0).to(device)
    b_tensor = inference_transform(Image.fromarray(bengraham_rgb)).unsqueeze(0).to(device)
    c_flip = torch.flip(c_tensor, dims=[3])
    b_flip = torch.flip(b_tensor, dims=[3])

    max_side = max(orig_w, orig_h)
    scale = min(1.0, 640.0 / float(max_side)) if max_side > 0 else 1.0
    disp_w = max(INPUT_SIZE, int(round(orig_w * scale)))
    disp_h = max(INPUT_SIZE, int(round(orig_h * scale)))
    disp_rgb_u8 = np.array(img_pil.resize((disp_w, disp_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    resized_pil = Image.fromarray(disp_rgb_u8)

    # --- 1. Dual-Backbone 2-View MC-TTA Ensemble Inference ---
    v2s_model.eval()
    dn_model.eval()
    enable_dropout(v2s_model)
    enable_dropout(dn_model)

    predictions = []
    with torch.no_grad():
        for p_idx in range(MC_PASSES):
            cv_in = c_flip if p_idx % 2 == 1 else c_tensor
            bv_in = b_flip if p_idx % 2 == 1 else b_tensor
            p_v2s = F.softmax(v2s_model(cv_in), dim=1)
            p_dn = F.softmax(dn_model(bv_in), dim=1)
            p_blend = W_V2S * p_v2s + W_DN * p_dn
            predictions.append(p_blend.cpu().numpy())

    predictions_matrix = np.vstack(predictions)
    mean_probs = np.mean(predictions_matrix, axis=0)
    std_probs = np.std(predictions_matrix, axis=0)

    predictions_class_idx = decode_hybrid_ordinal(mean_probs)
    confidence = float(mean_probs[predictions_class_idx] * 100)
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

    # --- 2. Multi-Layer LayerCAM Generation (Strict Retinal ROI Masking) ---
    v2s_model.eval()
    targets = [ClassifierOutputTarget(predictions_class_idx)]
    grayscale_cam = cam(input_tensor=c_tensor, targets=targets)[0, :]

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

    cam_img_pil = Image.fromarray(visualization)
    buffered = io.BytesIO()
    cam_img_pil.save(buffered, format="JPEG", quality=92)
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
        "clinical_uncertainty": round(uncertainty, 2),
        "predictive_entropy": round(predictive_entropy, 4),
        "class_probabilities": class_probabilities,
        "triage": triage,
        "image_quality": image_quality,
        "original_resized_base64": f"data:image/jpeg;base64,{orig_str}",
        "bengraham_base64": f"data:image/jpeg;base64,{bg_str}",
        "heatmap_base64": f"data:image/jpeg;base64,{img_str}",
        "telemetry": {
            "model_name": "5-Cohort Dual Ensemble (EffNetV2-S CLAHE + DenseNet-121 BenGraham)",
            "mc_passes": MC_PASSES,
            "input_resolution": f"{INPUT_SIZE}x{INPUT_SIZE}",
            "gradcam_target_layer": "EffNetV2-S features[-4..-1] LayerCAM (ROI-Masked)",
            "device": str(device),
            "inference_ms": elapsed_ms,
        },
    }
