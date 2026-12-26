# V2X SENTINEL — Machine Learning-Based Misbehavior Detection for Connected Autonomous Vehicles

[![BTech Major Project](https://img.shields.io/badge/BTech%20Major%20Project-CSE-00F0FF?style=for-the-badge)](https://github.com/P-77cloud/Major-Project-V2X-Anomaly-Detection)
[![Active Models](https://img.shields.io/badge/ML%20Engines-LightGBM%20%26%20Random%20Forest-10B981?style=for-the-badge)](https://github.com/P-77cloud/Major-Project-V2X-Anomaly-Detection)
[![Test Accuracy](https://img.shields.io/badge/Unseen--Sender%20Accuracy-96.19%25-38BDF8?style=for-the-badge)](backend/models/evaluation_results.json)
[![Dataset](https://img.shields.io/badge/Dataset-VeReMi%20Extension%20(20%20Classes)-8B5CF6?style=for-the-badge)](backend/app/config.py)
[![Stack](https://img.shields.io/badge/Stack-React%2018%20%2B%20FastAPI-F59E0B?style=for-the-badge)](backend/app/main.py)

---

## Project Overview

**V2X SENTINEL** is an end-to-end Machine Learning-powered Vehicular Security Operations Center (SOC) and Misbehavior Detection System (MDS) for Connected Autonomous Vehicles (CAVs) communicating over **5.9 GHz DSRC (IEEE 802.11p)** and **5G C-V2X (PC5)** using **SAE J2735 Basic Safety Messages (BSM)**.

The repository combines:
- A **React + Vite + Tailwind CSS + Recharts** dark cybersecurity SOC dashboard with 7 interactive operational modules.
- A **FastAPI** production inference, dataset inspection, and background model training microservice (`backend/`).
- A **79-feature strictly causal kinematic and trajectory engineering pipeline** trained and evaluated with strict **sender-grouped (`GroupShuffleSplit`) zero-leakage validation** across all **20 VeReMi Extension classes** (`C0`–`C19`).

---

## Problem Statement

Modern V2X networks rely on Public Key Infrastructure (PKI) certificates (e.g., SCMS) to verify sender authenticity. However, valid cryptographic signatures cannot prevent **insider attacks** or compromised On-Board Units (OBUs) from transmitting physically impossible or deceptive telemetry—such as **GPS position teleportation**, **phantom emergency braking**, **message replay**, **channel flooding DoS**, or **multi-pseudonym Sybil clusters**.

Static rule-based checks struggle against subtle offset drift and realistic GNSS sensor noise, whereas deep sequential models often introduce high inference latency on resource-constrained Roadside Units (RSUs). **V2X SENTINEL** solves this by extracting causal multi-frame physical consistency residuals and serving **LightGBM** and **Random Forest** multi-class classifiers via FastAPI.

---

## Key Features

1. **Main SOC Dashboard (`/`)**
   - Live FastAPI backend connectivity badge, synced active production model & evaluation KPIs, VeReMi Extension traffic activity trends, attack category distribution, RSU cluster view, and incident forensic modal.
2. **Dataset Management & Chunked CSV Ingestion (`/dataset`)**
   - Memory-safe chunked inspection across multi-gigabyte CSV telemetry (`3,194,808` VeReMi Extension records), missing-value schema auditing, paginated preview search/filtering, and CSV file upload (`POST /api/dataset/upload`, capped at `100 MB`).
3. **Model Training & Evaluation Studio (`/training`)**
   - Compares the two live backend classifiers (**LightGBM Gradient Boosted Forest** and **Random Forest Classifier**) using actual unseen-vehicle holdout metrics, one-click production engine switching (`POST /api/model/select`), background Python training pipeline (`POST /api/model/train`), `79`-feature schema inspector, interactive `20x20` + binary confusion matrix, 20-class report, feature importance, ROC curve, and convergence checkpoints.
4. **Real-Time V2X Traffic Monitor (`/monitor`)**
   - Spatial highway radar streaming simulated vehicle BSM packets directly to FastAPI `/api/model/predict`, highlighting flagged misbehaviors, inference latency, telemetry plausibility checks, rogue node injection, and pseudonym quarantine actions.
5. **Threat & Misbehavior Analytics (`/threats`)**
   - Searchable incident forensics table with severity filters, dynamic 20-class taxonomy breakdown, feature attribution inspector, SCMS revocation controls, and downloadable JSON incident logs.
6. **Adversarial Attack Simulation Sandbox (`/simulation`)**
   - Interactive presets and custom parameter sliders for **Position Spoofing**, **Speed Anomaly**, **Sybil Attack**, **Message Replay**, and **DoS Channel Flooding**, returning real FastAPI predictions and top-3 candidate class probabilities.
7. **System Architecture Hub (`/architecture`)**
   - 4-tier technical blueprint spanning physical RF ingestion, kinematic plausibility filtering, dual-ML inference, and cooperative SCMS revocation.

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|  React 18 SOC Frontend (Vite :3000 -> /api proxy -> FastAPI :8000)          |
|  Dashboard | Dataset | Model Training | Live Radar | Threats | Simulation   |
+--------------------------------------+--------------------------------------+
                                       | REST / JSON
                                       v
+-----------------------------------------------------------------------------+
|  FastAPI Backend (backend/app/main.py)                                      |
|  +- /api/health             -> Runtime health & dataset registry            |
|  +- /api/dataset/*          -> Chunked Pandas CSV inspection & upload       |
|  +- /api/model/status|select-> Dual-model RAM registry & live switching     |
|  +- /api/model/train*       -> Background GroupShuffleSplit pipeline        |
|  +- /api/model/predict*     -> Single & vectorized batch inference          |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  79-Feature Causal Feature Pipeline & Preloaded Artifacts (backend/models/) |
|  extract_features_from_dict() / engineer_features_df() -> StandardScaler    |
|  -> LightGBM (400 trees, 96.19% Acc) / Random Forest (200 trees, 94.96% Acc)|
+-----------------------------------------------------------------------------+
```

---

## Technologies Used

- **Frontend:** React 18, Vite 6, Tailwind CSS 3, Recharts, Lucide React, React Router v6
- **Backend API:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, HTTPX
- **Machine Learning & Data Processing:** LightGBM, Scikit-Learn, Pandas, NumPy, Joblib
- **Verification & E2E Testing:** FastAPI `TestClient`, `httpx.AsyncClient`, Headless Chrome DevTools Protocol (`test_e2e_browser.js`)

---

## VeReMi Extension Dataset

Evaluated on the **VeReMi Extension** misbehavior benchmark (`mixalldata_clean.csv`):
- **Full Dataset Size:** `3,194,808` BSM records across `30` raw columns (`~1.13 GB`, `0` missing values).
- **Distribution:** `1,900,539` Normal BSMs (`59.49%`) and `1,294,269` Misbehavior BSMs (`40.51%`) across **20 Classes (`C0`–`C19`)**:
  - `C0`: Genuine / Normal BSM
  - `C1`–`C4`, `C18`: Position Spoofing / Offset / Sudden Leap attacks
  - `C5`–`C8`: Speed Anomaly / Offset attacks
  - `C9`, `C10`, `C19`: Eventual Stop, Disruptive Kinematics, Acceleration Outliers
  - `C11`–`C12`: Data Playback (Message Replay) & Delayed Stale Messages
  - `C13`–`C14`: DoS Random & Disruptive Channel Flooding
  - `C15`–`C16`: Sybil Grid & Random Vehicle Footprint attacks
  - `C17`: Heading / Yaw Angle Spoofing
- **Included Repository Smoke Sample:** [dataset/veremi_sample_v2x_bsm.csv](dataset/veremi_sample_v2x_bsm.csv) (`25` sample rows for immediate API smoke testing without requiring the full `1.13 GB` file).

---

## Machine Learning Pipeline: Random Forest & LightGBM

To prevent vehicle-identity memorization or future-target data leakage, `backend/app/services/feature_engineering.py` computes **79 strictly causal features** using only present and past frames per `senderPseudo`:
- Raw kinematics & noise channels (`posx..hedz_n`), speed/acceleration magnitudes, heading-velocity alignment (`hed_spd_cos`, `angle_diff`), tangential/normal acceleration, curvature & energy proxies, Sybil grid modulus/sine hashes, trailing delta residuals (`pos_pred_err`, `pos_trap_err`, `spd_pred_err`), jerk/yaw rates, duplicate/replay proximity (`replay_min_dist`), and rolling 5-packet variances.
- **Zero-Leakage Splitting:** `GroupShuffleSplit` on `sender` (`413,669` train packets across `3,154` senders vs. `101,245` untouched holdout test packets across `789` unseen senders, verified `0` sender overlap) plus 3-Fold `GroupKFold` CV (`93.86% ± 0.24%` mean accuracy).

### Verified Holdout Test Results (`101,245` Unseen-Sender Packets)

| Model | Trees | Test Accuracy | Weighted F1 | Macro F1 | Binary AUC-ROC | Batch Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (`LGBMClassifier`)** *(Production Default)* | 400 | **96.19%** | **95.99%** | **90.01%** | **0.9837** | 0.3119 ms/pkt |
| **Random Forest (`RandomForestClassifier`)** | 200 | **94.96%** | **94.39%** | **86.76%** | **0.9709** | — |

> **Note on Random Forest Binary Checkpoint (`> 100 MB` GitHub Limit):**  
> Because `backend/models/random_forest_v2x_model.joblib` is **`157.45 MB`**, it exceeds GitHub's standard `100 MB` file limit and is excluded via `.gitignore`. The repository includes `lightgbm_v2x_model.joblib` (`34.46 MB`), `scaler.joblib`, `evaluation_results.json`, `final_audit_results.json`, `feature_names.json`, and `class_mapping.json` so the backend runs immediately on clone. To regenerate the Random Forest checkpoint locally against your copy of `mixalldata_clean.csv`, run `python backend/train_dual_models.py`, or track it via Git LFS / GitHub Releases.

---

## Installation & Setup

### Prerequisites
- **Node.js** 18+ and **npm**
- **Python** 3.10+ and **pip**

### 1. Clone the Repository
```bash
git clone https://github.com/P-77cloud/Major-Project-V2X-Anomaly-Detection.git
cd Major-Project-V2X-Anomaly-Detection
```

### 2. Install Frontend Dependencies
```bash
npm install
```

### 3. Install Backend Dependencies
```bash
pip install -r backend/requirements.txt
```

---

## Running the Application Locally

Start the backend and frontend in two separate terminals:

**Terminal 1 — FastAPI ML Backend (`http://127.0.0.1:8000`)**
```powershell
python backend/run.py
```

**Terminal 2 — React Vite Frontend (`http://localhost:3000`)**
```powershell
npm run dev -- --port 3000
```

### Local Access URLs
- **SOC Web Application:** `http://localhost:3000`
- **FastAPI Root & Health:** `http://127.0.0.1:8000/api/health`
- **Interactive API Docs (Swagger UI):** `http://127.0.0.1:8000/docs`

---

## Model Training, Evaluation & Automated Tests

```powershell
# Re-train both LightGBM & Random Forest with GroupShuffleSplit + 3-Fold GroupKFold CV
python backend/train_dual_models.py

# Independently verify saved models against untouched unseen senders (0 overlap check)
python backend/final_audit_verify.py

# Run backend API & service verification tests
python backend/test_api.py
python backend/test_direct.py
python backend/test_model_api.py
python backend/test_model_async.py
python backend/test_model_service_direct.py
python backend/test_full_verification.py

# Verify production React build and Chrome end-to-end suite
npm run build
node test_e2e_browser.js
```

---

## Screenshots

| Main SOC Dashboard | Model Training & 20-Class Evaluation |
| :---: | :---: |
| ![Main SOC Dashboard](docs/screenshots/dashboard.png) | ![Model Training Studio](docs/screenshots/model-training.png) |

| Real-Time Spatial Radar Monitor | Adversarial Attack Simulation |
| :---: | :---: |
| ![Real-Time V2X Monitor](docs/screenshots/realtime-monitor.png) | ![Attack Simulation Sandbox](docs/screenshots/attack-simulation.png) |

---

## Team & Contribution Summary

- **Repository Owner / Lead Developer:** [@P-77cloud](https://github.com/P-77cloud) — End-to-end system design, V2X SOC frontend, FastAPI microservices, causal ML feature pipeline, model evaluation, and testing integration for BTech CSE Major Project.
- **Academic Track:** BTech Computer Science & Engineering — Connected Autonomous Vehicle Cybersecurity (V2X Misbehavior Detection).
