from fastapi import APIRouter, HTTPException, Query, status
from typing import Annotated, Optional

from app.models.schemas import (
    BSMPacketInput,
    PredictionResult,
    BatchBSMInput,
    BatchPredictionResponse,
    ModelStatusResponse,
    ModelSelectRequest,
    ModelTrainRequest,
    ModelTrainStatusResponse,
)
from app.services.model_service import model_service

router = APIRouter(prefix="/model", tags=["Machine Learning Inference"])


@router.get("/status", response_model=ModelStatusResponse)
def get_model_status(
    model_type: Annotated[Optional[str], Query(description="lightgbm or random_forest")] = None
):
    """
    Return model loading status, algorithm, number of estimators, trained classes,
    sample size, and feature schema.
    """
    return model_service.get_status(model_type=model_type)


@router.post("/select", response_model=ModelStatusResponse)
def select_production_model(payload: ModelSelectRequest):
    """
    Switch the deployed live production inference model ('lightgbm' or 'random_forest').
    All subsequent single, batch, and live monitoring predictions use the selected model.
    """
    try:
        return model_service.set_active_model(payload.model_type)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/train", response_model=ModelTrainStatusResponse)
def start_model_training(payload: ModelTrainRequest):
    """
    Launch a genuine non-blocking backend training pipeline using causal feature engineering
    and GroupShuffleSplit by sender ID.
    """
    try:
        return model_service.start_training_job(**payload.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/train/status", response_model=ModelTrainStatusResponse)
def get_model_training_status():
    """Poll real-time progress and evaluation summary of backend model training."""
    return model_service.get_training_status()


@router.post("/train/reset", response_model=ModelTrainStatusResponse)
def reset_model_training_banner():
    """Reset the training progress job banner only; preserves all saved production .joblib checkpoints."""
    try:
        return model_service.reset_training_status()
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))

@router.get("/metrics")
def get_model_metrics(
    model_type: Annotated[Optional[str], Query(description="lightgbm or random_forest")] = None
):
    """
    Return actual saved model evaluation metrics, per-class performance,
    confusion matrix (20x20 and binary aggregated), and Gini/split feature importances.
    """
    metrics_data = model_service.get_metrics(model_type=model_type)
    if not metrics_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model evaluation metrics not found. Please verify backend/models/evaluation_results.json"
        )
    return metrics_data

@router.post("/predict", response_model=PredictionResult)
def predict_bsm_packet(
    packet: BSMPacketInput,
    model_type: Annotated[Optional[str], Query(description="lightgbm or random_forest")] = None,
):
    """
    Accept a single BSM packet and return predicted class ID, attack name,
    malicious flag, confidence probabilities, and inference latency.
    """
    try:
        packet_dict = packet.model_dump()
        result = model_service.predict_single(packet_dict, model_type=model_type)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_bsm_batch(
    batch_input: BatchBSMInput,
    model_type: Annotated[Optional[str], Query(description="lightgbm or random_forest")] = None,
):
    """
    Accept multiple BSM packets and return vectorized predictions for each with high throughput.
    """
    try:
        packets_data = [p.model_dump() for p in batch_input.packets]
        chosen_model = model_type or batch_input.model_type
        result = model_service.predict_batch(packets_data, model_type=chosen_model)
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference error: {str(e)}"
        )
