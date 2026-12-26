import os
import re
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Query, HTTPException, Request, Header
from app.models.schemas import (
    DatasetInfo,
    DatasetInspectionResponse,
    ClassDistributionItem,
    ColumnInfo,
)
from app.services.dataset_inspector import DatasetInspectorService

router = APIRouter(prefix="/dataset", tags=["Dataset Inspection"])
UPLOAD_DIR = Path(__file__).resolve().parent.parent.parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@router.get("/list", response_model=List[DatasetInfo])
def list_datasets():
    """List available datasets, their filesystem existence, and sizes."""
    return DatasetInspectorService.get_datasets_info()

@router.get("/inspect", response_model=DatasetInspectionResponse)
def inspect_dataset(
    path: Optional[str] = Query(
        None,
        description="Path to CSV dataset file. If omitted, the default primary dataset is inspected.",
    ),
    chunk_size: int = Query(
        200_000,
        ge=10_000,
        le=1_000_000,
        description="Chunk size for memory-efficient chunked Pandas reading.",
    ),
    preview_count: int = Query(
        10,
        ge=1,
        le=100,
        description="Number of sample preview rows to return.",
    ),
    force_reload: bool = Query(
        False,
        description="Force bypass of in-memory inspection cache and re-read from disk.",
    ),
):
    """
    Perform a memory-efficient chunked inspection of the VeReMi Extension dataset.
    Returns total record count, column schemas, target column identification, and complete class/attack distribution.
    """
    try:
        return DatasetInspectorService.inspect_dataset(
            path=path,
            chunk_size=chunk_size,
            preview_count=preview_count,
            force_reload=force_reload,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dataset inspection error: {str(e)}")

@router.get("/classes", response_model=List[ClassDistributionItem])
def get_class_distribution(
    path: Optional[str] = Query(None, description="Path to CSV dataset file."),
):
    """Return the breakdown of attack categories and normal BSM records."""
    try:
        inspection = DatasetInspectorService.inspect_dataset(path=path)
        return inspection.class_distribution
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/columns", response_model=List[ColumnInfo])
def get_columns_info(
    path: Optional[str] = Query(None, description="Path to CSV dataset file."),
):
    """Return detailed schemas and data types for all columns in the dataset."""
    try:
        inspection = DatasetInspectorService.inspect_dataset(path=path)
        return inspection.columns_info
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/preview", response_model=List[Dict[str, Any]])
def get_dataset_preview(
    path: Optional[str] = Query(None, description="Path to CSV dataset file."),
    limit: int = Query(10, ge=1, le=100, description="Number of sample rows to retrieve."),
):
    """Return first N rows of the dataset as JSON."""
    try:
        inspection = DatasetInspectorService.inspect_dataset(path=path, preview_count=limit)
        return inspection.preview_rows[:limit]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=DatasetInspectionResponse)
async def upload_and_inspect_dataset(
    request: Request,
    x_filename: Optional[str] = Header(default="uploaded_bsm_trace.csv"),
):
    """
    Accept a CSV upload via streaming request body, store it safely in backend/uploads/
    (preserving the original dataset), and return a full chunked DatasetInspectionResponse.
    """
    safe_name = re.sub(r"[^A-Za-z0-9_.\-]", "_", os.path.basename(x_filename or "uploaded_bsm_trace.csv"))
    if not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv dataset files are supported.")

    dest_path = UPLOAD_DIR / safe_name
    max_upload_bytes = 100 * 1024 * 1024  # 100 MB safety cap
    total_written = 0
    try:
        with open(dest_path, "wb") as f:
            async for chunk in request.stream():
                if chunk:
                    total_written += len(chunk)
                    if total_written > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail="Uploaded CSV exceeds 100 MB safety limit.",
                        )
                    f.write(chunk)

        if total_written == 0:
            if dest_path.exists():
                dest_path.unlink()
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        return DatasetInspectorService.inspect_dataset(
            path=str(dest_path),
            preview_count=25,
            force_reload=True,
        )
    except HTTPException:
        if dest_path.exists() and total_written > max_upload_bytes:
            dest_path.unlink()
        raise
    except Exception as e:
        if dest_path.exists() and total_written == 0:
            dest_path.unlink()
        raise HTTPException(status_code=500, detail=f"CSV upload & inspection error: {str(e)}")
