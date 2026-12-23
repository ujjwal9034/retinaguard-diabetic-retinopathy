# RetinaGuard AI — Diabetic Retinopathy Screening & Patient Tracking

Multi-center Diabetic Retinopathy (DR) screening web platform built with **Next.js**, **Express + SQLite**, and a **PyTorch FastAPI microservice** powered by **4-Cohort `EfficientNetV2-S` (`288×288`)**.

## Key Features
- **5-Stage DR Classification (`0–4`)**: Trained & benchmarked across 4 international datasets (**APTOS 2019**, **IDRiD**, **Messidor-2**, and **EyePACS Balanced**).
- **2-View Monte Carlo Dropout (30 Passes)**: Reports mean confidence alongside uncertainty (`±%`) and triggers specialist review alerts for borderline cases.
- **ROI-Masked Multi-Layer LayerCAM**: Highlights affected retinal regions inside the eye field cleanly without black-border bleed.
- **Photo Quality Gatekeeper**: Rejects blurry, completely dark, or non-eye uploads (`HTTP 422`) before inference.
- **Role-Based Doctor & Patient Portals**:
  - **Doctor Dashboard** (`doctor123`): Overview KPIs, Single & Both-Eyes (`OD + OS`) screening, patient registration, before-vs-now visit timeline, doctor notes & follow-up dates, and printable PDF reports.
  - **Patient Portal** (`PT-2026-001` / PIN `1234`): Private view of personal reports, timeline chart, and doctor advice.

---

## Prerequisites
- **Python 3.9+** (`3.10` / `3.11` recommended)
- **Node.js 22.5+** *(required for built-in `node:sqlite` in `api-gateway`)*

---

## How to Run (Mac / Linux & Windows)

Open **3 separate terminals** inside the cloned project root folder:

### Terminal 1 — AI Inference Microservice (`Port 8000`)
**Mac / Linux:**
```bash
cd ai-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Windows (PowerShell):**
```powershell
cd ai-service
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

### Terminal 2 — API Gateway + SQLite Database (`Port 3000`)
*(Mac, Linux, and Windows PowerShell — same commands)*
```bash
cd api-gateway
npm install
node server.js
```

---

### Terminal 3 — Next.js Web App (`Port 3001`)
*(Mac, Linux, and Windows PowerShell — same commands)*
```bash
cd frontend
npm install
npm run dev -- -p 3001
```

Open **http://localhost:3001** in your browser.

---

## Default Evaluation Login Credentials
- **Doctor Dashboard Password:** `doctor123`
- **Patient Portal:** `PT-2026-001` (PIN: `1234`) or click **`Demo Login Help (?)`** on the login screen.
