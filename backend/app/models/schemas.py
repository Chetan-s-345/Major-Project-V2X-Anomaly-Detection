from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

# ==========================================
# Dataset Schemas
# ==========================================

class DatasetInfo(BaseModel):
    id: str
    name: str
    path: str
    exists: bool
    file_size_bytes: int
    file_size_mb: float
    file_size_gb: float
    description: str
    is_primary: bool

class ColumnInfo(BaseModel):
    name: str
    dtype: str
    sample_values: List[Any] = Field(default_factory=list)
    missing_count: int = 0
    missing_pct: float = 0.0

class ClassDistributionItem(BaseModel):
    class_id: Any
    class_name: str
    category: str
    severity: str
    count: int
    percentage: float

class DatasetInspectionResponse(BaseModel):
    dataset_path: str
    filename: str
    file_size_bytes: int
    file_size_mb: float
    file_size_gb: float
    total_records: int
    total_columns: int
    columns: List[str]
    target_column: str
    task_type: str  # "Multiclass Classification (19 Attacks + Normal)"
    normal_count: int
    attack_count: int
    anomaly_rate_pct: float
    class_distribution: List[ClassDistributionItem]
    columns_info: List[ColumnInfo]
    preview_rows: List[Dict[str, Any]]
    traffic_trend: List[Dict[str, Any]] = Field(default_factory=list)
    inspection_time_seconds: float
    chunk_size: int
    memory_efficient: bool = True

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    python_version: str
    available_datasets: List[DatasetInfo]

# ==========================================
# Machine Learning Model Schemas (Phase 3 & 4)
# ==========================================

class BSMPacketInput(BaseModel):
    """
    Standard SAE J2735 / VeReMi BSM Kinematic Packet Payload.
    Allows flexibility: kinematic features can be supplied directly or with noise fields.
    """
    vehicle_id: Optional[str] = Field(default="0xV2X-TEST", description="Vehicle pseudonym or MAC identifier")
    timestamp: Optional[str] = Field(default=None, description="Time of packet transmission")
    type: Optional[float] = Field(default=2.0, description="BSM packet type identifier")
    
    # Position
    posx: float = Field(default=0.0, description="Longitudinal coordinate X (meters)")
    posy: float = Field(default=0.0, description="Lateral coordinate Y (meters)")
    posz: float = Field(default=0.0, description="Elevation coordinate Z (meters)")
    posx_n: Optional[float] = Field(default=None, description="Reported position X with sensor noise")
    posy_n: Optional[float] = Field(default=None, description="Reported position Y with sensor noise")
    posz_n: Optional[float] = Field(default=None, description="Reported position Z with sensor noise")

    # Velocity
    spdx: float = Field(default=0.0, description="Speed vector X (m/s)")
    spdy: float = Field(default=0.0, description="Speed vector Y (m/s)")
    spdz: float = Field(default=0.0, description="Speed vector Z (m/s)")
    spdx_n: Optional[float] = Field(default=None, description="Speed vector X with sensor noise")
    spdy_n: Optional[float] = Field(default=None, description="Speed vector Y with sensor noise")
    spdz_n: Optional[float] = Field(default=None, description="Speed vector Z with sensor noise")

    # Acceleration
    aclx: float = Field(default=0.0, description="Acceleration vector X (m/s^2)")
    acly: float = Field(default=0.0, description="Acceleration vector Y (m/s^2)")
    aclz: float = Field(default=0.0, description="Acceleration vector Z (m/s^2)")
    aclx_n: Optional[float] = Field(default=None, description="Acceleration vector X with sensor noise")
    acly_n: Optional[float] = Field(default=None, description="Acceleration vector Y with sensor noise")
    aclz_n: Optional[float] = Field(default=None, description="Acceleration vector Z with sensor noise")

    # Heading / Orientation
    hedx: float = Field(default=1.0, description="Heading cosine vector X")
    hedy: float = Field(default=0.0, description="Heading sine vector Y")
    hedz: float = Field(default=0.0, description="Heading Z component")
    hedx_n: Optional[float] = Field(default=None, description="Heading vector X with sensor noise")
    hedy_n: Optional[float] = Field(default=None, description="Heading vector Y with sensor noise")
    hedz_n: Optional[float] = Field(default=None, description="Heading vector Z with sensor noise")

    # Optional precomputed magnitudes
    speed_mag: Optional[float] = Field(default=None, description="Total speed scalar magnitude")
    accel_mag: Optional[float] = Field(default=None, description="Total acceleration scalar magnitude")
    pos_noise_mag: Optional[float] = Field(default=None, description="Position noise distance")
    spd_noise_mag: Optional[float] = Field(default=None, description="Speed noise magnitude")
    acl_noise_mag: Optional[float] = Field(default=None, description="Acceleration noise magnitude")
    hed_noise_mag: Optional[float] = Field(default=None, description="Heading noise magnitude")

    # Optional temporal delta / streaming hints
    dt: Optional[float] = Field(default=None, description="Time delta since previous packet (seconds)")
    model_type: Optional[str] = Field(default=None, description="Model to run: 'lightgbm' or 'random_forest'")

    class Config:
        extra = "allow"

class CandidateClass(BaseModel):
    class_id: int
    name: str
    probability: float

class PredictionResult(BaseModel):
    predicted_class_id: int
    class_name: str
    verification_status: Optional[str] = "VERIFIED"
    is_malicious: bool
    category: str
    severity: str
    confidence_pct: float
    anomaly_score: float
    inference_latency_ms: float
    model_used: Optional[str] = "lightgbm"
    top_candidates: List[CandidateClass] = Field(default_factory=list)
    action: str
    vehicle_id: str
    timestamp: str

class BatchBSMInput(BaseModel):
    packets: List[BSMPacketInput]
    model_type: Optional[str] = Field(default=None, description="Model to run: 'lightgbm' or 'random_forest'")

class BatchItemResult(BaseModel):
    packet_index: int
    predicted_class_id: int
    class_name: str
    is_malicious: bool
    category: str
    severity: str
    confidence_pct: float
    anomaly_score: float
    vehicle_id: str

class BatchPredictionResponse(BaseModel):
    total_packets: int
    normal_packets: int
    malicious_packets: int
    total_latency_ms: float
    avg_latency_per_sample_ms: float
    throughput_samples_per_second: float
    model_used: Optional[str] = "lightgbm"
    predictions: List[BatchItemResult]

class ModelStatusResponse(BaseModel):
    status: str
    is_ready: bool
    model_loaded: Optional[bool] = True
    active_model: Optional[str] = None
    production_model: Optional[str] = None
    models_loaded: Optional[Dict[str, bool]] = None
    model_name: Optional[str] = None
    algorithm: Optional[str] = None
    n_estimators: Optional[int] = None
    trained_classes_count: Optional[int] = None
    features_count: Optional[int] = None
    features: Optional[List[str]] = None
    load_duration_seconds: Optional[float] = None
    model_file_size_mb: Optional[float] = None
    training_samples: Optional[int] = None
    overall_accuracy_pct: Optional[float] = None
    weighted_f1_pct: Optional[float] = None
    macro_f1_pct: Optional[float] = None
    auc_roc: Optional[float] = None
    error: Optional[str] = None


class ModelSelectRequest(BaseModel):
    model_type: str = Field(..., description="Production model key: 'lightgbm' or 'random_forest'")


class ModelTrainRequest(BaseModel):
    model_type: str = Field(default="lightgbm", description="'lightgbm' or 'random_forest'")
    n_estimators: Optional[int] = Field(default=None, ge=10, le=1000)
    max_depth: Optional[int] = Field(default=None, ge=3, le=50)
    learning_rate: float = Field(default=0.07, gt=0.0, le=1.0)
    num_leaves: int = Field(default=127, ge=7, le=512)
    test_split: float = Field(default=0.20, ge=0.10, le=0.40)
    random_seed: int = Field(default=42, ge=0, le=99999)
    dataset_path: Optional[str] = None
    sample_hash_threshold: int = Field(default=160, ge=20, le=1000)
    persist_artifacts: bool = Field(default=True)
    set_as_production: bool = Field(default=True)


class ModelTrainStatusResponse(BaseModel):
    is_training: bool
    status: str
    model_type: Optional[str] = None
    progress_pct: int = 0
    stage_index: int = -1
    stage_name: str = "Idle"
    message: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: float = 0.0
    config: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    last_result: Optional[Dict[str, Any]] = None
