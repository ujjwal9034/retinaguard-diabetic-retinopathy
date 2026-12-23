import io
import time
import base64
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# 1. Initialize FastAPI
app = FastAPI(title="Diabetic Retinopathy Inference Microservice")
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)
classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative DR']
MC_PASSES = 30
INPUT_SIZE = 288
WEIGHTS_FILE = "efficientnet_v2_s_4cohort_288.pth"

# 2. Define Preprocessing & Transforms (matched with Phase 2 CLAHE training)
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


def crop_black_borders(img_rgb: np.ndarray, tol: int = 10) -> np.ndarray:
    r0, r1, c0, c1 = get_crop_box(img_rgb, tol=tol)
    return img_rgb[r0:r1, c0:c1]


def apply_clahe_fundus(img_rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    cropped = crop_black_borders(img_rgb)
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    merged = cv2.merge((cl, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


inference_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load the Model
print("Loading model weights...")
model = models.efficientnet_v2_s(weights=None)
model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(p=0.3, inplace=True),
    torch.nn.Linear(model.classifier[1].in_features, 5),
)
model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=device))
model.to(device)
model.eval()

TOTAL_PARAMS = sum(p.numel() for p in model.parameters())

# Initialize Multi-Scale LayerCAM (28x28 + 14x14 + 7x7 clinical lesion fusion)
target_layers = [model.features[-4], model.features[-3], model.features[-2], model.features[-1]]
cam = LayerCAM(model=model, target_layers=target_layers)

def enable_dropout(m):
    for layer in m.modules():
        if layer.__class__.__name__.startswith('Dropout'):
            layer.train()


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

    # Reject clearly non-retinal images (blue/cool scenes, bright documents, screenshots)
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
        "model_name": "EfficientNetV2-S (4-Cohort APTOS+IDRiD+Messidor2+EyePACS Ordinal-CLAHE)",
        "weights_file": WEIGHTS_FILE,
        "total_parameters": TOTAL_PARAMS,
        "classes": classes,
        "mc_passes": MC_PASSES,
        "input_resolution": f"{INPUT_SIZE}x{INPUT_SIZE}",
        "gradcam_target_layer": "model.features[-4..-1] LayerCAM (ROI-Masked)",
        "device": str(device),
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    start_time = time.perf_counter()

    # Read incoming multipart/form-data image buffer
    image_bytes = await image.read()
    try:
        img_pil = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    # Quality & Non-Retinal Gatekeeper
    image_quality = assess_fundus_quality(img_pil)

    # Preprocess (Circular crop + LAB CLAHE matched with Phase 2 training)
    raw_rgb = np.array(img_pil, dtype=np.uint8)
    orig_h, orig_w = raw_rgb.shape[:2]
    r0, r1, c0, c1 = get_crop_box(raw_rgb)
    cropped_rgb = cv2.resize(raw_rgb[r0:r1, c0:c1], (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    clahe_rgb = apply_clahe_fundus(cropped_rgb, size=INPUT_SIZE)
    clahe_pil = Image.fromarray(clahe_rgb)
    input_tensor = inference_transform(clahe_pil).unsqueeze(0).to(device)
    input_flip = torch.flip(input_tensor, dims=[3])

    # Preserve exact original aspect ratio at sharp display resolution (up to 640px)
    max_side = max(orig_w, orig_h)
    scale = min(1.0, 640.0 / float(max_side)) if max_side > 0 else 1.0
    disp_w = max(INPUT_SIZE, int(round(orig_w * scale)))
    disp_h = max(INPUT_SIZE, int(round(orig_h * scale)))
    disp_rgb_u8 = np.array(img_pil.resize((disp_w, disp_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    resized_pil = Image.fromarray(disp_rgb_u8)

    # --- 1. 2-View MC-TTA Dropout Inference ---
    model.eval()
    enable_dropout(model)

    predictions = []
    with torch.no_grad():
        for p_idx in range(MC_PASSES):
            view = input_flip if p_idx % 2 == 1 else input_tensor
            outputs = model(view)
            probs = F.softmax(outputs, dim=1)
            predictions.append(probs.cpu().numpy())

    predictions_matrix = np.vstack(predictions)
    mean_probs = np.mean(predictions_matrix, axis=0)
    std_probs = np.std(predictions_matrix, axis=0)

    predictions_class_idx = int(np.argmax(mean_probs))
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

    # --- 2. Multi-Layer LayerCAM Generation (Strict Retinal ROI Masking, zero black-border bleed) ---
    targets = [ClassifierOutputTarget(predictions_class_idx)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

    dr0 = int(round(r0 * disp_h / orig_h))
    dr1 = max(dr0 + 1, min(disp_h, int(round(r1 * disp_h / orig_h))))
    dc0 = int(round(c0 * disp_w / orig_w))
    dc1 = max(dc0 + 1, min(disp_w, int(round(c1 * disp_w / orig_w))))

    # Build strict circular fundus tissue ROI mask (exclude black corners & rim artifact)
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

    # Convert crisp overlay back to PIL Image, then to high-quality Base64 JPEG
    cam_img_pil = Image.fromarray(visualization)
    buffered = io.BytesIO()
    cam_img_pil.save(buffered, format="JPEG", quality=92)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    # Pixel-aligned sharp original preview for interactive overlay slider
    orig_buffered = io.BytesIO()
    resized_pil.save(orig_buffered, format="JPEG", quality=92)
    orig_str = base64.b64encode(orig_buffered.getvalue()).decode("utf-8")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
    triage = build_triage_recommendation(predictions_class_idx, uncertainty, predictive_entropy)

    # --- 3. Return JSON to the Express Gateway ---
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
        "heatmap_base64": f"data:image/jpeg;base64,{img_str}",
        "telemetry": {
            "model_name": "EfficientNetV2-S (4-Cohort APTOS+IDRiD+Messidor2+EyePACS Ordinal-CLAHE)",
            "mc_passes": MC_PASSES,
            "input_resolution": f"{INPUT_SIZE}x{INPUT_SIZE}",
            "gradcam_target_layer": "features[-4..-1] LayerCAM (ROI-Masked)",
            "device": str(device),
            "inference_ms": elapsed_ms,
        },
    }