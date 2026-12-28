# RetinaGuard AI — V6 5-Cohort Diabetic Retinopathy Screening & Patient Tracking

A full-stack **Diabetic Retinopathy (DR)** screening web application built with **Next.js**, **Express + SQLite**, and **PyTorch FastAPI**. It grades all **5 Diabetic Retinopathy stages (0–4)** from retinal fundus scans using **V6 RetinaGuard** (**EfficientNetV2-S** core + **ConvNeXt-Tiny** + **DenseNet-121** trained across **5 international cohorts, `21,984` scans**), uses **30-pass Monte Carlo Dropout (`MC-TTA`)** for live confidence & doubt estimation (`±σ`), visualizes affected retinal lesions via **Circular Rim-Masked LayerCAM / Grad-CAM** + **CLAHE** + **Ben Graham Lesion View**, and separates **Doctor** and **Patient** records.

---

## Key Features
- **5-Stage DR Classification (`0–4`)**: Trained and benchmarked across **5 global cohorts** (**APTOS 2019**, **DDR**, **Messidor-2**, **EyePACS Balanced**, and **IDRiD** — **21,984** graded scans, **4,400** unbiased held-out test scans) by combining three diverse architectures:
  - **EfficientNetV2-S (`320×320`)** with **LAB-CLAHE** illumination normalization (`30%` weight)
  - **ConvNeXt-Tiny (`288×288`)** pretrained on ImageNet-22k with **Ben Graham** local contrast (`35%` weight)
  - **DenseNet-121 (`320×320`)** with **Ben Graham** local contrast (`35%` weight)
  - Plus **Camera-Agnostic 2.5% Rim Masking**, **Power Temperature Calibration (`α = 1.2771`, `0.0109 ECE`)**, and **Hybrid Cumulative Safety Decoding**.
- **Live 30-Pass Monte Carlo Dropout (`MC-TTA`)**: Runs 30 Monte Carlo dropout forward passes across 4 geometric views (`p = 0.3` dropout active) to compute realistic prediction confidence, epistemic doubt (`±%` std), and predictive entropy, automatically flagging borderline scans for doctor review while keeping predictions consistent.
- **Dual Explainable AI Views (`ROI-Masked LayerCAM` + `Ben Graham Lesion View`)**: Masks attention strictly inside the circular retinal field (zero black-border spillover) and provides an interactive **Lesion View** contrast toggle, opacity slider, and side-by-side comparison.
- **Photo Quality Gatekeeper**: Automatically rejects blank, dark, blurry, or non-eye uploads (`HTTP 422`) before AI grading.
- **Role-Based Doctor & Patient Portals**:
  - **Doctor Dashboard**: Clinic overview stats, Single Eye & Both Eyes (`R + L`) screening, 4 sample test scans (`Stage 0`, `Stage 2`, `Stage 3`, `Stage 4`), patient registration, before-vs-now visit timeline chart, doctor review notes, follow-up scheduling, and printable PDF reports.
  - **Patient Portal**: Private read-only login (`Patient ID + PIN`) showing only that patient's saved reports, stage timeline, and doctor advice.

---

## V6 5-Cohort Benchmark Summary (`Heterogeneous 3-Model Ensemble — Hybrid Guard`)

| Test Dataset | Overall Accuracy (`100%`) | QWK | Macro-F1 | Referable DR AUC (`S2+`) | High-Certainty Cases (`@50% Coverage`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **APTOS 2019 (`n=550`)** | **83.09%** *(Argmax 83.45%)* | **0.9180** | 0.6858 | **0.9891** | **98.18%** *(0.9872 QWK)* |
| **DDR (`n=3,131`)** | **85.44%** *(Argmax 85.72%)* | **0.8918** | 0.6671 | **0.9796** | **97.44%** *(0.9841 QWK)* |
| **Messidor-2 (`n=262`)** | **79.77%** | 0.8327 | **0.7839** | **0.9576** | **88.55%** *(0.9079 QWK)* |
| **EyePACS Balanced (`n=354`)** | **57.34%** *(Argmax 57.63%)* | 0.7737 | 0.5728 | **0.9583** | **70.06%** *(0.8636 QWK)* |
| **IDRiD (`n=103`)** | **60.19%** *(Argmax 62.14%)* | 0.7390 | 0.5621 | **0.9407** | **82.35%** *(0.8989 QWK)* |
| **All-5 Combined (`n=4,400`)** | **81.95%** *(Argmax 82.25%)* | **0.8838** | **0.7012** | **0.9786** | **96.41%** *(0.9788 QWK)* |

Pre-generated training/evaluation scripts (`v6_experiment/`), metrics (`eval_v6_results.json`), and publication figures (`fig_v6_*`) are inside [`research_pipeline/`](research_pipeline/). The ready-to-run V6 model checkpoints (`ai-service/v6_v2s_clahe_320_best.pth`, `ai-service/v6_convnext_bg_288_best.pth`, `ai-service/v6_densenet_bg_320_best.pth`) are already included—no retraining needed!

---

## Project Structure

```text
retinaguard-diabetic-retinopathy/
├── ai-service/          # Python FastAPI + PyTorch V6 3-Model Ensemble & LayerCAM (Port 8000)
├── api-gateway/         # Node.js Express + SQLite database & RBAC auth (Port 3000)
├── frontend/            # Next.js 16 React web app (Port 3001)
└── research_pipeline/   # 5-cohort training/evaluation scripts, JSON metrics & paper figures
```

---

## Prerequisites (Install Once Before Running)

1. **Git** — to clone the repository.
2. **Python `3.9` – `3.12`** — check with `python --version` (Windows) or `python3 --version` (Mac/Linux).
3. **Node.js `22.5+`** *(IMPORTANT: older Node 18/20 will fail on `node:sqlite`!)* — download LTS `22+` from [nodejs.org](https://nodejs.org/) and check with `node -v`.

---

## Step 1: Clone the Repository

Open your terminal / PowerShell and run:

```bash
git clone https://github.com/ujjwal9034/retinaguard-diabetic-retinopathy.git
cd retinaguard-diabetic-retinopathy
```

> **Note:** All commands below assume you open **3 separate terminal windows/tabs**, each starting inside the `retinaguard-diabetic-retinopathy` root folder.

---

## Step 2: Run All 3 Services (Copy & Paste)

### Terminal 1 — AI Inference Microservice (`Port 8000`)

#### Option A: Mac / Linux Terminal
```bash
cd ai-service
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

#### Option B: Windows PowerShell
```powershell
cd ai-service
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

#### Option C: Windows Command Prompt (`cmd.exe`)
```bat
cd ai-service
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

*Wait until you see:* `Uvicorn running on http://0.0.0.0:8000` *(leave this terminal open)*.  
*(On subsequent runs, you don't need to reinstall packages—just activate `.venv` and run `uvicorn app:app --host 0.0.0.0 --port 8000`.)*

---

### Terminal 2 — API Gateway & SQLite Database (`Port 3000`)

**Same commands for Mac, Linux, and Windows PowerShell / CMD:**
```bash
cd api-gateway
npm install
node server.js
```

*Wait until you see:* `Express API Gateway listening to port 3000` *(leave this terminal open)*.  
*(On first startup, SQLite automatically creates `api-gateway/data/retinaguard.db` with 6 sample patient profiles.)*

---

### Terminal 3 — Next.js Frontend Web App (`Port 3001`)

**Same commands for Mac, Linux, and Windows PowerShell / CMD:**
```bash
cd frontend
npm install
npm run dev -- -p 3001
```

*Wait until you see:* `Ready in ...` and `Local: http://localhost:3001`.

---

## Step 3: Open & Test the Web App

Open **http://localhost:3001** in Chrome / Edge / Safari.

### Default Login Credentials
- **Doctor Dashboard Password:** `doctor123`
- **Patient Login IDs:** `PT-2026-001` through `PT-2026-006` (**Access PIN:** `1234`)
- You can also click **`Demo Login Help (?)`** below the login card to auto-fill credentials in 1 click.

### Quick 1-Minute Demo Walkthrough
1. Log in as **Doctor** (`doctor123`).
2. Click **`Scan & Check`** (or **`+ Check New Eye Scan`** on Home).
3. Use **`Load Sample Scan...`** (`Stage 0`, `Stage 2`, `Stage 3`, or `Stage 4`) or upload any eye scan image and click **`Check Eye Scan`**.
4. View the predicted DR stage, **Model Confidence**, **Prediction Doubt (`±%`)**, **5-Stage Scale**, and **AI Heatmap View** (toggle **Lesion View**, adjust opacity slider, or switch to Side-by-Side).
5. Open **`Patients`** tab to see timeline progression charts, add doctor review notes + next checkup date, and click **`Logout`** to verify private **`Patient Login`** (`PT-2026-001` / `1234`).

---

## Troubleshooting

| Problem | Cause & Quick Fix |
| :--- | :--- |
| **`ERR_UNKNOWN_BUILTIN_MODULE: node:sqlite`** | Your Node.js version is older than `22.5`. Install Node.js **v22 LTS** or newer from [nodejs.org](https://nodejs.org/) and re-run `node server.js`. |
| **Windows: `Activate.ps1 cannot be loaded because running scripts is disabled`** | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in PowerShell before `.\.venv\Scripts\Activate.ps1` (or use `cmd.exe` with `.venv\Scripts\activate.bat`). |
| **`uvicorn` / `uvicorn: command not found`** | Make sure the virtual environment is activated (`(.venv)` shows in your prompt) and `pip install -r requirements.txt` succeeded, or run `.venv/bin/uvicorn app:app --port 8000` (Mac) / `.venv\Scripts\uvicorn.exe app:app --port 8000` (Windows). |
| **AI service shows `Checking AI...` or `unreachable` on UI** | Ensure Terminal 1 (`Port 8000`) and Terminal 2 (`Port 3000`) are both running without errors, then refresh `http://localhost:3001`. |
| **Port `3000`, `3001`, or `8000` already in use** | Close old terminal tabs or kill the process using the port (Mac: `lsof -ti:8000 \| xargs kill -9`, Windows PowerShell: `Stop-Process -Id (Get-NetTCPConnection -LocalPort 8000).OwningProcess -Force`). |
