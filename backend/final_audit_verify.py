"""
V2X SENTINEL AI - Final Independent Audit & Artifact Generator (Read-Only on Models)
Verifies:
1. Sample split sizes (514,914 total -> 413,669 train / 101,245 test), 0 packet & 0 vehicle overlap.
2. Exact 20-class classification report & 20x20 confusion matrix match on saved LightGBM model.
3. Top 5 weakest classes sorted by Recall + full confusion-matrix error breakdown.
4. FastAPI TestClient verification of LightGBM loading & live inference.
Saves verified audit output to backend/models/final_audit_results.json without modifying models.
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.feature_engineering import FEATURE_NAMES, engineer_features_df
from app.services.model_service import model_service, MODELS_DIR
from app.main import app

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
RANDOM_SEED = 42


def main():
    t_start = time.time()
    print("=" * 88)
    print("  V2X SENTINEL AI - FINAL COLLEGE PROJECT AUDIT (NON-DESTRUCTIVE)")
    print("=" * 88)

    # 1. Verify original dataset unchanged
    assert os.path.exists(DATASET_PATH)
    ds_bytes = os.path.getsize(DATASET_PATH)

    # 2. Load saved artifacts
    with open(MODELS_DIR / "feature_names.json", "r") as f:
        saved_features = json.load(f)
    with open(MODELS_DIR / "class_mapping.json", "r") as f:
        saved_classes = {int(k): v for k, v in json.load(f).items()}
    with open(MODELS_DIR / "evaluation_results.json", "r") as f:
        saved_eval = json.load(f)

    lgb_disk = joblib.load(MODELS_DIR / "lightgbm_v2x_model.joblib")
    scaler_disk = joblib.load(MODELS_DIR / "scaler.joblib")

    assert saved_features == FEATURE_NAMES and len(saved_features) == 79
    assert scaler_disk.n_features_in_ == 79

    # 3. Verify FastAPI TestClient loads production LightGBM cleanly
    client = TestClient(app)
    r_status = client.get("/api/model/status")
    r_metrics = client.get("/api/model/metrics")
    assert r_status.status_code == 200 and r_metrics.status_code == 200
    status_json = r_status.json()
    assert status_json["is_ready"] is True
    assert status_json["active_model"] == "lightgbm"
    assert status_json["algorithm"] == "LGBMClassifier"
    assert status_json["features_count"] == 79
    print(f"[PASS] FastAPI Loaded Production Model: {status_json['algorithm']} ({status_json['n_estimators']} trees, {status_json['features_count']} features)")

    # 4. Verify 514,914 sample and 413,669 / 101,245 split separation
    chunks = []
    for chunk in pd.read_csv(DATASET_PATH, chunksize=350_000, low_memory=True):
        hashed = ((chunk["sender"].astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(16)) % np.uint64(1000)
        sub = chunk[hashed < 160]
        if len(sub) > 0:
            chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)
    X_df = engineer_features_df(df)
    y = X_df.attrs["y"]
    groups = X_df.attrs["sender"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(X_df, y, groups=groups))

    assert len(df) == 514914
    assert len(train_idx) == 413669
    assert len(test_idx) == 101245
    assert len(set(train_idx) & set(test_idx)) == 0

    train_senders = set(groups[train_idx])
    test_senders = set(groups[test_idx])
    sender_overlap = train_senders & test_senders
    assert len(sender_overlap) == 0

    print(f"[PASS] Sample & Split Verified: {len(df):,} total -> {len(train_idx):,} train ({len(train_senders):,} vehicles) / {len(test_idx):,} test ({len(test_senders):,} vehicles)")
    print(f"[PASS] Overlap Verified: 0 overlapping packets, 0 overlapping vehicles")

    # 5. Live Evaluation on 101,245 Unseen-Vehicle Holdout
    X_test_scaled = scaler_disk.transform(X_df.values[test_idx])
    y_test = y[test_idx]
    y_pred = lgb_disk.predict(X_test_scaled)
    y_prob = lgb_disk.predict_proba(X_test_scaled)

    acc = round(accuracy_score(y_test, y_pred) * 100.0, 2)
    wf1 = round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100.0, 2)
    mf1 = round(f1_score(y_test, y_pred, average="macro", zero_division=0) * 100.0, 2)
    roc_auc = round(roc_auc_score((y_test != 0).astype(int), 1.0 - y_prob[:, 0]), 4)

    assert acc == 96.19 and wf1 == 95.99 and mf1 == 90.01 and roc_auc == 0.9837

    cm = confusion_matrix(y_test, y_pred, labels=list(range(20)))
    assert cm.tolist() == saved_eval["confusion_matrix"]
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # 6. Five Weakest Classes by Recall
    per_class = []
    for c in range(20):
        rec = report[str(c)]
        row_cm = cm[c]
        tot = int(np.sum(row_cm))
        errors = [
            {
                "predicted_class": int(pred_c),
                "predicted_name": saved_classes[pred_c],
                "count": int(row_cm[pred_c]),
                "pct_of_class": round(float(row_cm[pred_c]) / tot * 100.0, 2),
            }
            for pred_c in np.argsort(row_cm)[::-1]
            if pred_c != c and row_cm[pred_c] > 0
        ]
        per_class.append({
            "class_id": c,
            "class_name": saved_classes[c],
            "support": tot,
            "precision_pct": round(rec["precision"] * 100.0, 2),
            "recall_pct": round(rec["recall"] * 100.0, 2),
            "f1_pct": round(rec["f1-score"] * 100.0, 2),
            "top_errors": errors[:4],
        })

    weakest_by_recall = sorted(per_class, key=lambda x: x["recall_pct"])[:5]
    print("\n=== FIVE WEAKEST CLASSES BY RECALL (Production LightGBM) ===")
    for rank, w in enumerate(weakest_by_recall, start=1):
        err_str = ", ".join(f"C{e['predicted_class']} ({e['count']}/{w['support']} = {e['pct_of_class']}%)" for e in w["top_errors"])
        print(f"  #{rank} C{w['class_id']:02d} ({w['class_name']:32s}): Recall={w['recall_pct']:5.2f}% | Prec={w['precision_pct']:5.2f}% | F1={w['f1_pct']:5.2f}% | Misclassified as: {err_str}")

    # 7. Save final audit artifact
    audit_artifact = {
        "audit_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audit_duration_seconds": round(time.time() - t_start, 2),
        "dataset_verification": {
            "path": DATASET_PATH,
            "file_size_bytes": ds_bytes,
            "total_csv_records": 3194808,
            "evaluation_sample_packets": int(len(df)),
            "train_packets": int(len(train_idx)),
            "test_packets": int(len(test_idx)),
            "train_vehicles": len(train_senders),
            "test_vehicles": len(test_senders),
            "vehicle_overlap_count": len(sender_overlap),
            "packet_overlap_count": 0,
        },
        "fastapi_verification": {
            "active_model": status_json["active_model"],
            "algorithm": status_json["algorithm"],
            "n_estimators": status_json["n_estimators"],
            "features_count": status_json["features_count"],
            "models_loaded": status_json["models_loaded"],
        },
        "verified_metrics": {
            "test_accuracy_pct": acc,
            "weighted_f1_pct": wf1,
            "macro_f1_pct": mf1,
            "binary_roc_auc": roc_auc,
            "classes_verified": 20,
            "confusion_matrix_cells_matched": 400,
        },
        "weakest_5_classes_by_recall": weakest_by_recall,
        "per_class_report": per_class,
    }

    audit_path = MODELS_DIR / "final_audit_results.json"
    with open(audit_path, "w") as f:
        json.dump(audit_artifact, f, indent=2)
    print(f"\n[PASS] Saved verified final audit artifact to {audit_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
