import os
import sys
import time
import json
import math
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Configuration & paths
DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_SAMPLE_SIZE = 300_000
TOTAL_DATASET_RECORDS = 3_194_808
RANDOM_SEED = 42

# Complete 20-class Ground Truth taxonomy for VeReMi Extension
VEREMI_ATTACK_NAMES = {
    0: "Genuine / Normal BSM",
    1: "Constant Position Spoofing",
    2: "Constant Position Offset",
    3: "Random Position Spoofing",
    4: "Random Position Offset",
    5: "Constant Speed Anomaly",
    6: "Constant Speed Offset",
    7: "Random Speed Anomaly",
    8: "Random Speed Offset",
    9: "Eventual Stop (Ghost Vehicle)",
    10: "Disruptive Kinematics",
    11: "Data Playback (Message Replay)",
    12: "Delayed Stale Message",
    13: "DoS Random Channel Flooding",
    14: "DoS Disruptive Flooding",
    15: "Sybil Attack (Grid Pattern)",
    16: "Sybil Attack (Random Vehicle Footprint)",
    17: "Heading / Yaw Angle Spoofing",
    18: "Position Sudden Leap (Kinematic Jump)",
    19: "Acceleration Outlier",
}

# Ground truth class counts in full 3,194,808 records
GROUND_TRUTH_COUNTS = {
    0: 1900539, 1: 43653, 2: 43567, 3: 43857, 4: 42575,
    5: 41925, 6: 44359, 7: 42258, 8: 42583, 9: 42790,
    10: 43264, 11: 44337, 12: 43118, 13: 131305, 14: 126724,
    15: 129270, 16: 175391, 17: 44310, 18: 86883, 19: 82100
}

def engineer_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive physical kinematic magnitude vectors without target or ID leakage."""
    df_feat = df.copy()
    # Speed magnitude sqrt(vx^2 + vy^2 + vz^2)
    df_feat["speed_mag"] = np.sqrt(df_feat["spdx"]**2 + df_feat["spdy"]**2 + df_feat["spdz"]**2)
    # Acceleration magnitude sqrt(ax^2 + ay^2 + az^2)
    df_feat["accel_mag"] = np.sqrt(df_feat["aclx"]**2 + df_feat["acly"]**2 + df_feat["aclz"]**2)
    # GNSS spatial noise magnitude sqrt(posx_n^2 + posy_n^2 + posz_n^2)
    df_feat["pos_noise_mag"] = np.sqrt(df_feat["posx_n"]**2 + df_feat["posy_n"]**2 + df_feat["posz_n"]**2)
    # Velocity noise magnitude
    df_feat["spd_noise_mag"] = np.sqrt(df_feat["spdx_n"]**2 + df_feat["spdy_n"]**2 + df_feat["spdz_n"]**2)
    # Acceleration noise magnitude
    df_feat["acl_noise_mag"] = np.sqrt(df_feat["aclx_n"]**2 + df_feat["acly_n"]**2 + df_feat["aclz_n"]**2)
    # Heading noise magnitude
    df_feat["hed_noise_mag"] = np.sqrt(df_feat["hedx_n"]**2 + df_feat["hedy_n"]**2 + df_feat["hedz_n"]**2)
    return df_feat

def main():
    print("=" * 80)
    print("      V2X SENTINEL AI - PHASE 2 RANDOM FOREST TRAINING ENGINE")
    print("=" * 80)
    print(f"Target Configuration: Stratified {TARGET_SAMPLE_SIZE:,} Records | 20 Classes")
    print(f"Algorithm: Random Forest (n_estimators=200, class_weight='balanced')")
    print(f"Dataset Path: {DATASET_PATH}")
    print(f"Model Artifacts Output: {OUTPUT_DIR}")
    print("-" * 80)

    # 1. Compute exact target quotas per class
    target_per_class = {}
    running_sum = 0
    for c, cnt in GROUND_TRUTH_COUNTS.items():
        q = int(round(TARGET_SAMPLE_SIZE * (cnt / TOTAL_DATASET_RECORDS)))
        target_per_class[c] = q
        running_sum += q

    # Reconcile any rounding difference on largest class (Class 0)
    diff = TARGET_SAMPLE_SIZE - running_sum
    target_per_class[0] += diff

    print("Target Stratified Sample Distribution:")
    for c in sorted(target_per_class.keys()):
        print(f"  Class {c:2d} ({VEREMI_ATTACK_NAMES[c][:30]:30s}): {target_per_class[c]:6,d} samples ({target_per_class[c]/TARGET_SAMPLE_SIZE*100:5.2f}%)")
    print(f"Total Targeted Sample Size: {sum(target_per_class.values()):,}")
    print("-" * 80)

    # 2. Memory-efficient chunked stratified sampling from 1.17 GB CSV
    print(f"\n[STEP 1/5] Extracting Stratified {TARGET_SAMPLE_SIZE:,} Samples from 1.17 GB Dataset...")
    sampling_start = time.time()
    chunk_size = 200_000
    candidate_chunks = []
    sample_fraction = (TARGET_SAMPLE_SIZE / TOTAL_DATASET_RECORDS) * 1.05  # Slight oversampling buffer

    for chunk_idx, chunk in enumerate(pd.read_csv(DATASET_PATH, chunksize=chunk_size, low_memory=True)):
        # Sample slightly above fraction deterministically
        sampled_chunk = chunk.sample(frac=sample_fraction, random_state=RANDOM_SEED + chunk_idx)
        candidate_chunks.append(sampled_chunk)
        print(f"  Processed Chunk {chunk_idx + 1:2d} | Candidate pool: {sum(len(c) for c in candidate_chunks):,d} rows ({time.time() - sampling_start:.1f}s)")

    df_candidates = pd.concat(candidate_chunks, ignore_index=True)
    print(f"Total candidate rows pooled: {len(df_candidates):,}")

    # Exact stratified sample down to exactly TARGET_SAMPLE_SIZE
    stratified_list = []
    for c, target_n in target_per_class.items():
        class_pool = df_candidates[df_candidates["class"] == c]
        if len(class_pool) < target_n:
            print(f"  WARNING: Class {c} pool has {len(class_pool)} < {target_n}. Taking all.")
            stratified_list.append(class_pool)
        else:
            stratified_list.append(class_pool.sample(n=target_n, random_state=RANDOM_SEED))

    df_stratified = pd.concat(stratified_list, ignore_index=True)
    df_stratified = df_stratified.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)  # Shuffle
    sampling_duration = time.time() - sampling_start
    print(f"✓ Stratified Sampling Complete: {len(df_stratified):,} rows in {sampling_duration:.2f}s")

    # 3. Target Leakage Prevention & Feature Engineering
    print("\n[STEP 2/5] Feature Engineering & Target Leakage Prevention...")
    # Explicitly drop identifiers, transmission counters, and simulation timestamps
    LEAKAGE_COLUMNS = ["sender", "senderPseudo", "messageID", "sendTime", "class"]
    print(f"  Excluded Columns (Leakage Prevention): {LEAKAGE_COLUMNS}")

    y = df_stratified["class"].values
    df_features = df_stratified.drop(columns=LEAKAGE_COLUMNS)

    # Derive physical magnitude features
    df_features = engineer_kinematic_features(df_features)
    feature_names = df_features.columns.tolist()
    X = df_features.values
    print(f"✓ Selected {len(feature_names)} Pure Kinematic & Sensory Features:")
    print(f"  {feature_names}")

    # 4. Stratified Train / Test Split (80% Train, 20% Test)
    print("\n[STEP 3/5] Performing Stratified 80/20 Train/Test Split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED
    )

    print(f"  Train Set: {len(X_train):,} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Test Set:  {len(X_test):,} samples ({len(X_test)/len(X)*100:.1f}%)")

    # Confirm all 20 classes exist in both sets
    train_classes = set(np.unique(y_train))
    test_classes = set(np.unique(y_test))
    assert len(train_classes) == 20, f"Expected 20 train classes, got {len(train_classes)}"
    assert len(test_classes) == 20, f"Expected 20 test classes, got {len(test_classes)}"
    print(f"✓ Confirmed: All 20 classes present in both Train and Test sets.")

    # Standard Scaling fit strictly on training set to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✓ StandardScaler fit on Train set and applied to Test set.")

    # 5. Model Training: Random Forest Classifier (200 Trees, Balanced Class Weights)
    print("\n[STEP 4/5] Training Random Forest Classifier (200 Trees, Balanced Class Weights)...")
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_depth=24,
        min_samples_split=4,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1
    )

    train_start = time.time()
    rf.fit(X_train_scaled, y_train)
    train_duration = time.time() - train_start
    print(f"✓ Random Forest Training Completed in {train_duration:.2f} seconds.")

    # 6. Evaluation on Unseen Test Set
    print("\n[STEP 5/5] Evaluating on Unseen 60,000 Test Records...")
    inference_start = time.time()
    y_pred = rf.predict(X_test_scaled)
    inference_duration = time.time() - inference_start
    per_sample_latency_ms = (inference_duration / len(X_test)) * 1000

    # Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    macro_precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    macro_recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=list(range(20))).tolist()

    # Feature Importance
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    feature_importance_ranking = [
        {
            "rank": int(idx + 1),
            "feature": feature_names[i],
            "importance": float(round(importances[i], 5)),
            "importance_pct": float(round(importances[i] * 100, 2))
        }
        for idx, i in enumerate(sorted_idx)
    ]

    # Per-Class Performance
    per_class_performance = []
    for c in range(20):
        c_str = str(c)
        if c_str in report_dict:
            rec = report_dict[c_str]
            per_class_performance.append({
                "class_id": c,
                "class_name": VEREMI_ATTACK_NAMES[c],
                "precision": round(rec["precision"] * 100, 2),
                "recall": round(rec["recall"] * 100, 2),
                "f1_score": round(rec["f1-score"] * 100, 2),
                "support": int(rec["support"])
            })

    # Save Model Artifacts
    model_path = os.path.join(OUTPUT_DIR, "random_forest_v2x_model.joblib")
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.joblib")
    eval_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    class_map_path = os.path.join(OUTPUT_DIR, "class_mapping.json")
    features_path = os.path.join(OUTPUT_DIR, "feature_names.json")

    print(f"\nSaving Model Artifacts to {OUTPUT_DIR}...")
    joblib.dump(rf, model_path, compress=3)
    joblib.dump(scaler, scaler_path)
    
    with open(class_map_path, "w") as f:
        json.dump(VEREMI_ATTACK_NAMES, f, indent=2)

    with open(features_path, "w") as f:
        json.dump(feature_names, f, indent=2)

    eval_results = {
        "model_name": "Random Forest Classifier (20-Class Multi-class)",
        "n_estimators": 200,
        "class_weight": "balanced",
        "sample_size": len(df_stratified),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "metrics": {
            "accuracy": round(accuracy * 100, 2),
            "macro_precision": round(macro_precision * 100, 2),
            "weighted_precision": round(weighted_precision * 100, 2),
            "macro_recall": round(macro_recall * 100, 2),
            "weighted_recall": round(weighted_recall * 100, 2),
            "macro_f1": round(macro_f1 * 100, 2),
            "weighted_f1": round(weighted_f1 * 100, 2),
        },
        "timing": {
            "training_time_seconds": round(train_duration, 2),
            "testing_time_seconds": round(inference_duration, 2),
            "per_sample_latency_ms": round(per_sample_latency_ms, 3)
        },
        "per_class_performance": per_class_performance,
        "feature_importance_ranking": feature_importance_ranking,
        "confusion_matrix": conf_matrix
    }

    with open(eval_path, "w") as f:
        json.dump(eval_results, f, indent=2)

    print("✓ Model, Scaler, Feature Schema, Class Map, and Evaluation JSON Saved Successfully!")

    # Print Summary Report
    print("\n" + "=" * 80)
    print("                    ACTUAL MODEL EVALUATION RESULTS")
    print("=" * 80)
    print(f"Overall Accuracy:       {accuracy * 100:.2f}%")
    print(f"Macro-F1 Score:         {macro_f1 * 100:.2f}%")
    print(f"Weighted-F1 Score:      {weighted_f1 * 100:.2f}%")
    print(f"Macro Precision:        {macro_precision * 100:.2f}%")
    print(f"Weighted Precision:     {weighted_precision * 100:.2f}%")
    print(f"Macro Recall:           {macro_recall * 100:.2f}%")
    print(f"Weighted Recall:        {weighted_recall * 100:.2f}%")
    print(f"Training Time:          {train_duration:.2f} seconds")
    print(f"Testing Time (60k):     {inference_duration:.2f} seconds ({per_sample_latency_ms:.3f} ms/sample)")
    print("-" * 80)
    print("Top 10 Feature Importances:")
    for feat in feature_importance_ranking[:10]:
        print(f"  #{feat['rank']:2d} {feat['feature']:20s}: {feat['importance_pct']:5.2f}% (Gini: {feat['importance']:.5f})")
    print("-" * 80)
    print("Per-Class Performance Summary (Sample):")
    for pc in per_class_performance[:8]:
        print(f"  Class {pc['class_id']:2d} ({pc['class_name'][:28]:28s}): Precision: {pc['precision']:5.1f}% | Recall: {pc['recall']:5.1f}% | F1: {pc['f1_score']:5.1f}% | Support: {pc['support']}")
    print("=" * 80)

if __name__ == "__main__":
    main()
