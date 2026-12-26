import os
from pathlib import Path
from typing import List, Dict, Optional

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent.parent
WORKSPACE_DIR = BASE_DIR
BACKEND_DIR = BASE_DIR / "backend"

# Candidate dataset paths (checked in priority order)
DATASET_CANDIDATES: List[Dict[str, str]] = [
    {
        "id": "veremi_full_1_17gb",
        "name": "VeReMi Extension Full Dataset (1.17 GB)",
        "path": r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv",
        "description": "Full VeReMi Extension Benchmark dataset with 3.19M records and 19 attack classes.",
        "is_primary": True,
    },
    {
        "id": "veremi_sample_workspace",
        "name": "VeReMi Sample V2X BSM (Workspace)",
        "path": str(WORKSPACE_DIR / "dataset" / "veremi_sample_v2x_bsm.csv"),
        "description": "Workspace sample BSM dataset (26 rows sample for smoke testing).",
        "is_primary": False,
    },
]

# Attack Class Taxonomy for VeReMi Extension (Classes 0 to 19)
VEREMI_ATTACK_MAPPING = {
    0: {"name": "Genuine / Normal BSM", "category": "Normal", "severity": "NONE"},
    1: {"name": "Constant Position Spoofing", "category": "Position Spoofing", "severity": "HIGH"},
    2: {"name": "Constant Position Offset", "category": "Position Spoofing", "severity": "HIGH"},
    3: {"name": "Random Position Spoofing", "category": "Position Spoofing", "severity": "HIGH"},
    4: {"name": "Random Position Offset", "category": "Position Spoofing", "severity": "HIGH"},
    5: {"name": "Constant Speed Anomaly", "category": "Speed Anomaly", "severity": "MEDIUM"},
    6: {"name": "Constant Speed Offset", "category": "Speed Anomaly", "severity": "MEDIUM"},
    7: {"name": "Random Speed Anomaly", "category": "Speed Anomaly", "severity": "MEDIUM"},
    8: {"name": "Random Speed Offset", "category": "Speed Anomaly", "severity": "MEDIUM"},
    9: {"name": "Eventual Stop (Ghost Vehicle)", "category": "Kinematic Anomaly", "severity": "CRITICAL"},
    10: {"name": "Disruptive Kinematics", "category": "Channel / Message", "severity": "HIGH"},
    11: {"name": "Data Playback (Message Replay)", "category": "Message Replay", "severity": "HIGH"},
    12: {"name": "Delayed Stale Message", "category": "Message Replay", "severity": "MEDIUM"},
    13: {"name": "DoS Random Channel Flooding", "category": "DoS / Channel Flooding", "severity": "CRITICAL"},
    14: {"name": "DoS Disruptive Flooding", "category": "DoS / Channel Flooding", "severity": "CRITICAL"},
    15: {"name": "Sybil Attack (Grid Pattern)", "category": "Sybil Attack", "severity": "CRITICAL"},
    16: {"name": "Sybil Attack (Random Vehicle Footprint)", "category": "Sybil Attack", "severity": "CRITICAL"},
    17: {"name": "Heading / Yaw Angle Spoofing", "category": "Heading Anomaly", "severity": "HIGH"},
    18: {"name": "Position Sudden Leap (Kinematic Jump)", "category": "Position Spoofing", "severity": "CRITICAL"},
    19: {"name": "Acceleration Outlier", "category": "Speed Anomaly", "severity": "HIGH"},
}

def get_active_dataset_path(preferred_path: Optional[str] = None) -> str:
    """Return an accessible dataset path: preferred_path if exists, otherwise first existing candidate."""
    if preferred_path and os.path.exists(preferred_path):
        return preferred_path
    
    for candidate in DATASET_CANDIDATES:
        p = candidate["path"]
        if os.path.exists(p):
            return p
            
    # Default fallback
    return str(WORKSPACE_DIR / "dataset" / "veremi_sample_v2x_bsm.csv")
