import sys
from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.services.dataset_inspector import DatasetInspectorService

router = APIRouter(prefix="/health", tags=["Health & Status"])

@router.get("", response_model=HealthResponse)
def get_health_status():
    """Return backend service status, runtime environment, and available datasets."""
    datasets = DatasetInspectorService.get_datasets_info()
    return HealthResponse(
        status="healthy",
        service="V2X-SENTINEL ML Backend",
        version="2.0.0-phase2",
        python_version=sys.version.split()[0],
        available_datasets=datasets,
    )
