import os
import time
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from app.config import (
    DATASET_CANDIDATES,
    VEREMI_ATTACK_MAPPING,
    get_active_dataset_path,
)
from app.models.schemas import (
    DatasetInfo,
    ColumnInfo,
    ClassDistributionItem,
    DatasetInspectionResponse,
)

# Global in-memory cache for inspection results to ensure sub-millisecond subsequent queries
_INSPECTION_CACHE: Dict[str, DatasetInspectionResponse] = {}

class DatasetInspectorService:
    @staticmethod
    def get_datasets_info() -> List[DatasetInfo]:
        """List all configured dataset candidates and their actual filesystem status/size."""
        results = []
        for candidate in DATASET_CANDIDATES:
            path_str = candidate["path"]
            exists = os.path.exists(path_str)
            size_bytes = os.path.getsize(path_str) if exists else 0
            size_mb = round(size_bytes / (1024 * 1024), 2)
            size_gb = round(size_bytes / (1024 * 1024 * 1024), 2)

            results.append(
                DatasetInfo(
                    id=candidate["id"],
                    name=candidate["name"],
                    path=path_str,
                    exists=exists,
                    file_size_bytes=size_bytes,
                    file_size_mb=size_mb,
                    file_size_gb=size_gb,
                    description=candidate["description"],
                    is_primary=candidate.get("is_primary", False),
                )
            )
        return results

    @staticmethod
    def inspect_dataset(
        path: Optional[str] = None,
        chunk_size: int = 200_000,
        preview_count: int = 10,
        force_reload: bool = False,
    ) -> DatasetInspectionResponse:
        """
        Perform a memory-efficient chunked inspection of the CSV dataset.
        Reads row by row in chunks, aggregating counts and statistics without loading the full 1.17 GB file into RAM.
        """
        if path and not os.path.exists(path):
            raise FileNotFoundError(f"Requested dataset file not found at: {path}")
        active_path = path if path else get_active_dataset_path(None)
        if not os.path.exists(active_path):
            raise FileNotFoundError(f"Dataset file not found at: {active_path}")

        # Check cache unless force_reload is requested or preview_count exceeds cached sample
        cache_key = f"{active_path}_{chunk_size}"
        if not force_reload and cache_key in _INSPECTION_CACHE:
            cached = _INSPECTION_CACHE[cache_key]
            if len(cached.preview_rows) >= min(preview_count, cached.total_records):
                return cached

        start_time = time.time()
        file_size_bytes = os.path.getsize(active_path)
        file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
        file_size_gb = round(file_size_bytes / (1024 * 1024 * 1024), 3)
        filename = os.path.basename(active_path)

        # Initialize chunked accumulators
        total_records = 0
        columns: List[str] = []
        dtypes_dict: Dict[str, str] = {}
        missing_counts: Dict[str, int] = {}
        class_value_counts: Dict[Any, int] = {}
        preview_rows: List[Dict[str, Any]] = []
        target_column = "class"
        time_bins: Dict[int, Dict[str, int]] = {}
        time_col: Optional[str] = None

        # Read dataset in chunks
        chunk_iter = pd.read_csv(
            active_path,
            chunksize=chunk_size,
            low_memory=True,
        )

        for chunk_idx, chunk in enumerate(chunk_iter):
            total_records += len(chunk)

            if chunk_idx == 0:
                columns = chunk.columns.tolist()
                dtypes_dict = {col: str(chunk[col].dtype) for col in columns}
                missing_counts = {col: 0 for col in columns}

                # Identify target column: prefer 'class', then 'label', then 'attack_type'
                if "class" in columns:
                    target_column = "class"
                elif "label" in columns:
                    target_column = "label"
                elif "attack_type" in columns:
                    target_column = "attack_type"
                else:
                    target_column = columns[-1]

                if "sendTime" in columns:
                    time_col = "sendTime"
                elif "timestamp" in columns:
                    time_col = "timestamp"

                # Extract sample preview rows from the first chunk
                preview_sample = chunk.head(max(preview_count, 25)).replace({np.nan: None})
                preview_rows = preview_sample.to_dict(orient="records")

            # Accumulate missing counts
            chunk_nulls = chunk.isnull().sum()
            for col in columns:
                missing_counts[col] += int(chunk_nulls.get(col, 0))

            # Accumulate target column distribution
            if target_column in chunk.columns:
                val_counts = chunk[target_column].value_counts(dropna=False)
                for k, v in val_counts.items():
                    # Normalize key (e.g. integer 0 or string 'Normal')
                    clean_k = int(k) if pd.notnull(k) and isinstance(k, (int, np.integer, float)) and float(k).is_integer() else (str(k) if pd.notnull(k) else "Missing")
                    class_value_counts[clean_k] = class_value_counts.get(clean_k, 0) + int(v)

            # Accumulate chunked traffic trend vectorized (avoids 3.19M Python lambda calls holding GIL)
            if target_column in chunk.columns:
                if pd.api.types.is_numeric_dtype(chunk[target_column]):
                    is_norm = (chunk[target_column].fillna(-1) == 0)
                else:
                    is_norm = chunk[target_column].astype(str).str.strip().str.lower().isin(["0", "0.0", "normal", "none"])
                norm_n = int(is_norm.sum())
                anom_n = int(len(chunk) - norm_n)
            else:
                norm_n, anom_n = len(chunk), 0

            # Bucket into up to 12 simulation windows across the dataset
            if time_col and time_col in chunk.columns and pd.api.types.is_numeric_dtype(chunk[time_col]):
                # Use hour/3600s slice modulo 24 or sequential bin
                bins = (chunk[time_col].fillna(0).astype(float) // 3600.0).astype(int) % 24
                for b_val in bins.unique():
                    mask = (bins == b_val)
                    b_int = int(b_val)
                    if b_int not in time_bins:
                        time_bins[b_int] = {"normal": 0, "anomalous": 0}
                    if target_column in chunk.columns:
                        bn = int(is_norm[mask].sum())
                        ba = int(mask.sum()) - bn
                    else:
                        bn, ba = int(mask.sum()), 0
                    time_bins[b_int]["normal"] += bn
                    time_bins[b_int]["anomalous"] += ba
            else:
                b_int = chunk_idx % 12
                if b_int not in time_bins:
                    time_bins[b_int] = {"normal": 0, "anomalous": 0}
                time_bins[b_int]["normal"] += norm_n
                time_bins[b_int]["anomalous"] += anom_n

        duration = round(time.time() - start_time, 2)

        # Build column info models
        columns_info = []
        for col in columns:
            miss_cnt = missing_counts.get(col, 0)
            miss_pct = round((miss_cnt / total_records) * 100, 2) if total_records > 0 else 0.0
            sample_vals = [row.get(col) for row in preview_rows[:3]]
            columns_info.append(
                ColumnInfo(
                    name=col,
                    dtype=dtypes_dict.get(col, "unknown"),
                    sample_values=sample_vals,
                    missing_count=miss_cnt,
                    missing_pct=miss_pct,
                )
            )

        # Build class distribution and categorize normal vs anomalous
        class_distribution: List[ClassDistributionItem] = []
        normal_count = 0
        attack_count = 0

        # Sort classes: integers first, then others
        sorted_keys = sorted(
            class_value_counts.keys(),
            key=lambda x: (isinstance(x, str), x if not isinstance(x, str) else str(x)),
        )

        for cid in sorted_keys:
            cnt = class_value_counts[cid]
            pct = round((cnt / total_records) * 100, 2) if total_records > 0 else 0.0

            # Map known metadata if available
            if isinstance(cid, int) and cid in VEREMI_ATTACK_MAPPING:
                meta = VEREMI_ATTACK_MAPPING[cid]
                cname = meta["name"]
                cat = meta["category"]
                sev = meta["severity"]
            elif str(cid).lower() in ["0", "normal", "none"]:
                cname = "Normal / Genuine BSM"
                cat = "Normal"
                sev = "NONE"
            else:
                cname = f"Attack Class {cid}"
                cat = "Misbehavior Attack"
                sev = "HIGH"

            if cid == 0 or str(cid).lower() in ["0", "normal"]:
                normal_count += cnt
            else:
                attack_count += cnt

            class_distribution.append(
                ClassDistributionItem(
                    class_id=cid,
                    class_name=cname,
                    category=cat,
                    severity=sev,
                    count=cnt,
                    percentage=pct,
                )
            )

        anomaly_rate = round((attack_count / total_records) * 100, 2) if total_records > 0 else 0.0
        task_type = (
            f"Multiclass Classification ({len(class_distribution) - 1} Attack Classes + Normal)"
            if len(class_distribution) > 2
            else "Binary Classification (Normal vs Anomaly)"
        )

        traffic_trend = []
        for b_key in sorted(time_bins.keys()):
            n_val = time_bins[b_key]["normal"]
            a_val = time_bins[b_key]["anomalous"]
            traffic_trend.append({
                "time": f"{b_key:02d}:00",
                "total": n_val + a_val,
                "normal": n_val,
                "anomalous": a_val,
            })

        response = DatasetInspectionResponse(
            dataset_path=active_path,
            filename=filename,
            file_size_bytes=file_size_bytes,
            file_size_mb=file_size_mb,
            file_size_gb=file_size_gb,
            total_records=total_records,
            total_columns=len(columns),
            columns=columns,
            target_column=target_column,
            task_type=task_type,
            normal_count=normal_count,
            attack_count=attack_count,
            anomaly_rate_pct=anomaly_rate,
            class_distribution=class_distribution,
            columns_info=columns_info,
            preview_rows=preview_rows,
            traffic_trend=traffic_trend,
            inspection_time_seconds=duration,
            chunk_size=chunk_size,
            memory_efficient=True,
        )

        # Cache result
        _INSPECTION_CACHE[cache_key] = response
        return response
