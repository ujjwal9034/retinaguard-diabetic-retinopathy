# RetinaGuard AI — Diabetic Retinopathy Screening & Patient Tracking

A full-stack **Diabetic Retinopathy (DR)** screening web application built with **Next.js**, **Express + SQLite**, and **PyTorch FastAPI**. It detects all **5 Diabetic Retinopathy stages (0–4)** from retinal eye scans, estimates prediction certainty across **30 passes**, highlights affected areas using an **eye-only AI heatmap (ROI-Masked LayerCAM)**, and stores visit history separately for **Doctors** and **Patients**.

---

## Key Features
- **5-Stage DR Classification (`0–4`)**: Trained and benchmarked across **4 international datasets** (**APTOS 2019**, **IDRiD**, **Messidor-2**, and **EyePACS Balanced**) using **EfficientNetV2-S (`288×288`)** with CLAHE lighting enhancement.
- **30-Pass Confidence & Doubt Check (2-View MC-TTA)**: Flags borderline or uncertain scans automatically so a doctor can double-check them.
- **Clean AI Heatmap (ROI-Masked LayerCAM)**: Focuses only inside the circular retinal field with an interactive opacity slider and side-by-side comparison (zero black-corner spillover).
- **Photo Quality Gatekeeper**: Automatically rejects blank, blurry, or non-eye images (`HTTP 422`) before grading.
- **Role-Based Doctor & Patient Portals**:
  - **Doctor Dashboard**: Clinic overview stats, Single Eye & Both Eyes (`R + L`) screening, sample test scans, patient registration, before-vs-now visit comparison chart, doctor remarks, follow-up dates, and printable PDF reports.
  - **Patient Portal**: Private read-only login (`Patient ID + PIN`) where patients see only their own reports, timeline chart, and doctor advice.

---

## 4-Dataset Benchmark Summary (`EffNetV2S_4Cohort_Ordinal288`)

| Test Dataset | Overall Accuracy (`100%`) | QWK | Macro ROC-AUC | High-Certainty Cases (`@50% Coverage`) |
| :--- | :---: | :---: | :---: | :---: |
| **APTOS 2019 (`n=550`)** | **83.45%** | 0.8982 | 0.9406 | **97.82%** *(0.9836 QWK)* |
| **Messidor-2 (`n=262`)** | **76.72%** | 0.8182 | 0.9070 | **87.02%** *(0.9113 QWK)* |
| **IDRiD (`n=103`)** | **63.11%** | 0.7905 | 0.8782 | **82.35%** *(0.9101 QWK)* |
| **EyePACS Balanced (`n=354`)** | **55.08%** | 0.7748 | 0.8592 | **67.23%** *(0.8721 QWK)* |
| **All-4 Combined (`n=1,269`)** | **72.58%** | 0.8588 | 0.9241 | **89.43%** *(0.9522 QWK)* |

Pre-generated training/ablation scripts and research paper charts (`fig1`–`fig7`) are inside [`research_pipeline/`](research_pipeline/). The ready-to-run model checkpoint (`ai-service/efficientnet_v2_s_4cohort_288.pth`) is already included—no retraining needed!

---

## Project Structure

```text
retinaguard-diabetic-retinopathy/
├── ai-service/          # Python FastAPI + PyTorch inference & LayerCAM (Port 8000)
├── api-gateway/         # Node.js Express + SQLite database & RBAC auth (Port 3000)
├── frontend/            # Next.js 16 React web app (Port 3001)
└── research_pipeline/   # Multi-cohort training scripts, JSON summaries & paper figures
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
3. Use **`Load Sample Scan...`** (`Stage 0`, `Stage 2`, or `Stage 4`) or upload any eye scan image and click **`Check Eye Scan`**.
4. View the predicted DR stage, **Model Confidence**, **Prediction Doubt (`±%`)**, **5-Stage Scale**, and **AI Heatmap View** (adjust opacity slider or switch to Side-by-Side).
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
