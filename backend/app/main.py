import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health, dataset, model
from app.services.model_service import model_service

app = FastAPI(
    title="V2X SENTINEL AI - Misbehavior Detection Engine",
    description=(
        "FastAPI backend for V2X SENTINEL: Real-Time BSM Misbehavior Detection, "
        "VeReMi Extension Dataset Inspection, and Dual LightGBM / Random Forest Modeling."
    ),
    version="2.0.0",
)

# Enable CORS for React frontend (explicit origins when credentials=True; configurable via CORS_ORIGINS)
default_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
]
extra_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=default_origins + extra_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(health.router, prefix="/api")
app.include_router(dataset.router, prefix="/api")
app.include_router(model.router, prefix="/api")

@app.get("/")
def root():
    return {
        "message": "V2X SENTINEL AI Backend is running.",
        "phase": "Production - Dual ML Inference, Training & Evaluation Microservices",
        "docs_url": "/docs",
        "api_endpoints": {
            "health": "/api/health",
            "model_status": "/api/model/status",
            "model_metrics": "/api/model/metrics",
            "model_select": "/api/model/select",
            "model_train": "/api/model/train",
            "model_train_status": "/api/model/train/status",
            "model_train_reset": "/api/model/train/reset",
            "model_predict": "/api/model/predict",
            "model_predict_batch": "/api/model/predict/batch",
            "dataset_list": "/api/dataset/list",
            "dataset_inspect": "/api/dataset/inspect",
            "dataset_classes": "/api/dataset/classes",
            "dataset_columns": "/api/dataset/columns",
            "dataset_preview": "/api/dataset/preview",
            "dataset_upload": "/api/dataset/upload",
        },
    }
