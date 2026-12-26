import os
import sys
import time
import json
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
import lightgbm as lgb

# Add backend directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.feature_engineering import FEATURE_NAMES, engineer_features_df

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

GROUND_TRUTH_COUNTS = {
    0: 1900539, 1: 43653, 2: 43567, 3: 43857, 4: 42575,
    5: 41925, 6: 44359, 7: 42258, 8: 42583, 9: 42790,
    10: 43264, 11: 44337, 12: 43118, 13: 131305, 14: 126724,
    15: 129270, 16: 175391, 17: 44310, 18: 86883, 19: 82100
}


def main():
    print("=" * 85)
    print("   V2X SENTINEL AI - ADVANCED ML OPTIMIZATION & CHAMPION MODEL SELECTION")
    print("=" * 85)
    print(f"Target Configuration: 300,000 Stratified Records | 20 Classes | 56 Kinematic Features")
    print(f"Dataset Path: {DATASET_PATH}")
    print(f"Model Artifacts Output: {OUTPUT_DIR}")
    print("-" * 85)

    # 1. Stratified quotas
    target_per_class = {}
    running_sum = 0
    for c, cnt in GROUND_TRUTH_COUNTS.items():
        q = int(round(TARGET_SAMPLE_SIZE * (cnt / TOTAL_DATASET_RECORDS)))
        target_per_class[c] = q
        running_sum += q
    target_per_class[0] += (TARGET_SAMPLE_SIZE - running_sum)

    # 2. Extract stratified samples from the 1.17 GB CSV
    print("\n[STEP 1/6] Extracting Stratified 300,000 Samples from 1.17 GB Dataset...")
    sampling_start = time.time()
    chunk_size = 250_000
    candidate_chunks = []
    sample_fraction = (TARGET_SAMPLE_SIZE / TOTAL_DATASET_RECORDS) * 1.15

    for chunk_idx, chunk in enumerate(pd.read_csv(DATASET_PATH, chunksize=chunk_size, low_memory=True)):
        sampled_chunk = chunk.sample(frac=sample_fraction, random_state=RANDOM_SEED + chunk_idx)
        candidate_chunks.append(sampled_chunk)
        print(f"  Processed Chunk {chunk_idx + 1:2d} | Candidate pool: {sum(len(c) for c in candidate_chunks):,d} rows ({time.time() - sampling_start:.1f}s)")

    df_candidates = pd.concat(candidate_chunks, ignore_index=True)
    stratified_list = []
    for c, target_n in target_per_class.items():
        class_pool = df_candidates[df_candidates["class"] == c]
        if len(class_pool) < target_n:
            stratified_list.append(class_pool)
        else:
            stratified_list.append(class_pool.sample(n=target_n, random_state=RANDOM_SEED))

    df_stratified = pd.concat(stratified_list, ignore_index=True)
    df_stratified = df_stratified.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"✓ Stratified Sampling Complete: {len(df_stratified):,} rows in {time.time() - sampling_start:.2f}s")

    # 3. Feature Engineering & Target Leakage Prevention
    print("\n[STEP 2/6] Engineering 56 Physical Kinematic & Sensory Features...")
    feat_start = time.time()
    LEAKAGE_COLUMNS = ["sender", "senderPseudo", "messageID", "sendTime", "class"]
    y = df_stratified["class"].values
    df_raw = df_stratified.drop(columns=LEAKAGE_COLUMNS)

    df_features = engineer_features_df(df_raw)
    feature_names = df_features.columns.tolist()
    assert feature_names == FEATURE_NAMES, "Feature names do not match specification"
    X = df_features.values
    print(f"✓ Engineered {len(feature_names)} features in {time.time() - feat_start:.2f}s")

    # 4. Stratified 80/20 Train / Test Split
    print("\n[STEP 3/6] Performing Strict Stratified 80/20 Split (Zero Leakage)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED
    )
    print(f"  Train Set: {len(X_train):,} samples (80.0%)")
    print(f"  Test Set:  {len(X_test):,} samples (20.0% - HELD OUT)")

    # Standard Scaler fit ONLY on Train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✓ StandardScaler fit exclusively on Train Set.")

    # 5. Train & Benchmark Candidate Models
    print("\n[STEP 4/6] Training & Benchmarking Models on Held-out 60,000 Test Records...")

    # Model A: Optimized Random Forest Classifier (200 trees, balanced_subsample, max_depth=30)
    print("\n  [Candidate 1] Training Optimized Random Forest Classifier (200 trees, balanced_subsample)...")
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        max_depth=30,
        min_samples_split=3,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=0
    )
    t0_rf = time.time()
    rf.fit(X_train_scaled, y_train)
    time_rf_fit = time.time() - t0_rf

    t0_rf_pred = time.time()
    y_pred_rf = rf.predict(X_test_scaled)
    time_rf_pred = time.time() - t0_rf_pred
    acc_rf = accuracy_score(y_test, y_pred_rf) * 100
    wf1_rf = f1_score(y_test, y_pred_rf, average="weighted", zero_division=0) * 100
    mf1_rf = f1_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100

    print(f"    ✓ RF Fit: {time_rf_fit:.1f}s | Pred: {time_rf_pred:.2f}s")
    print(f"      Accuracy:    {acc_rf:.2f}% (vs Baseline: 55.07% -> +{acc_rf - 55.07:.2f}%)")
    print(f"      Weighted F1: {wf1_rf:.2f}%")
    print(f"      Macro F1:    {mf1_rf:.2f}%")

    # Model B: High-Performance Gradient Boosting (LightGBM 400 trees, lr=0.07, num_leaves=127)
    print("\n  [Candidate 2] Training Optimized LightGBM Classifier (400 trees, lr=0.07, leaves=127)...")
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.07,
        num_leaves=127,
        max_depth=16,
        min_child_samples=25,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multiclass",
        num_class=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1
    )
    t0_lgb = time.time()
    lgb_clf.fit(X_train_scaled, y_train)
    time_lgb_fit = time.time() - t0_lgb

    t0_lgb_pred = time.time()
    y_pred_lgb = lgb_clf.predict(X_test_scaled)
    time_lgb_pred = time.time() - t0_lgb_pred
    acc_lgb = accuracy_score(y_test, y_pred_lgb) * 100
    wf1_lgb = f1_score(y_test, y_pred_lgb, average="weighted", zero_division=0) * 100
    mf1_lgb = f1_score(y_test, y_pred_lgb, average="macro", zero_division=0) * 100

    print(f"    ✓ LightGBM Fit: {time_lgb_fit:.1f}s | Pred: {time_lgb_pred:.2f}s")
    print(f"      Accuracy:    {acc_lgb:.2f}% (vs Baseline: 55.07% -> +{acc_lgb - 55.07:.2f}%)")
    print(f"      Weighted F1: {wf1_lgb:.2f}%")
    print(f"      Macro F1:    {mf1_lgb:.2f}%")

    # Select Champion Model
    if acc_lgb >= acc_rf:
        champion_model = lgb_clf
        champion_name = "LightGBM Gradient Boosted Decision Forest"
        champion_algo = "LGBMClassifier"
        champion_pred = y_pred_lgb
        champion_fit_time = time_lgb_fit
        champion_pred_time = time_lgb_pred
        champion_acc = acc_lgb
        champion_wf1 = wf1_lgb
        champion_mf1 = mf1_lgb
    else:
        champion_model = rf
        champion_name = "Optimized Random Forest Classifier"
        champion_algo = "RandomForestClassifier"
        champion_pred = y_pred_rf
        champion_fit_time = time_rf_fit
        champion_pred_time = time_rf_pred
        champion_acc = acc_rf
        champion_wf1 = wf1_rf
        champion_mf1 = mf1_rf

    print(f"\n✓ Champion Model Selected: {champion_name} ({champion_acc:.2f}% Accuracy)")

    # 6. Comprehensive Final Evaluation on Held-Out 60,000 Test Records
    print("\n[STEP 5/6] Generating Comprehensive Final Evaluation Metrics...")
    per_sample_latency_ms = (champion_pred_time / len(X_test)) * 1000

    macro_precision = precision_score(y_test, champion_pred, average="macro", zero_division=0) * 100
    weighted_precision = precision_score(y_test, champion_pred, average="weighted", zero_division=0) * 100
    macro_recall = recall_score(y_test, champion_pred, average="macro", zero_division=0) * 100
    weighted_recall = recall_score(y_test, champion_pred, average="weighted", zero_division=0) * 100

    report_dict = classification_report(y_test, champion_pred, output_dict=True, zero_division=0)
    conf_matrix = confusion_matrix(y_test, champion_pred, labels=list(range(20))).tolist()

    # Feature Importance Ranking
    importances = champion_model.feature_importances_
    # Normalize importances so sum is 1.0 (LGBM returns split counts or gains)
    total_imp = np.sum(importances) if np.sum(importances) > 0 else 1.0
    norm_importances = importances / total_imp

    sorted_idx = np.argsort(norm_importances)[::-1]
    feature_importance_ranking = [
        {
            "rank": int(idx + 1),
            "feature": feature_names[i],
            "importance": float(round(norm_importances[i], 5)),
            "importance_pct": float(round(norm_importances[i] * 100, 2))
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

    # Save Artifacts
    print("\n[STEP 6/6] Saving Production Model Artifacts to backend/models/...")
    model_path = os.path.join(OUTPUT_DIR, "random_forest_v2x_model.joblib")
    scaler_path = os.path.join(OUTPUT_DIR, "scaler.joblib")
    eval_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    class_map_path = os.path.join(OUTPUT_DIR, "class_mapping.json")
    features_path = os.path.join(OUTPUT_DIR, "feature_names.json")

    joblib.dump(champion_model, model_path, compress=3)
    joblib.dump(scaler, scaler_path)

    with open(class_map_path, "w") as f:
        json.dump(VEREMI_ATTACK_NAMES, f, indent=2)

    with open(features_path, "w") as f:
        json.dump(feature_names, f, indent=2)

    eval_results = {
        "model_name": f"{champion_name} (VeReMi 20-Class)",
        "algorithm": champion_algo,
        "n_estimators": getattr(champion_model, "n_estimators", 400),
        "class_weight": "balanced_subsample / gradient boosted",
        "sample_size": len(df_stratified),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "metrics": {
            "accuracy": round(champion_acc, 2),
            "macro_precision": round(macro_precision, 2),
            "weighted_precision": round(weighted_precision, 2),
            "macro_recall": round(macro_recall, 2),
            "weighted_recall": round(weighted_recall, 2),
            "macro_f1": round(champion_mf1, 2),
            "weighted_f1": round(champion_wf1, 2),
            "baseline_accuracy": 55.07,
            "accuracy_improvement": round(champion_acc - 55.07, 2),
        },
        "candidate_models": {
            "RandomForestClassifier": {
                "n_estimators": 200,
                "accuracy": round(acc_rf, 2),
                "weighted_f1": round(wf1_rf, 2),
                "macro_f1": round(mf1_rf, 2),
                "fit_time_seconds": round(time_rf_fit, 2)
            },
            "LGBMClassifier": {
                "n_estimators": 400,
                "accuracy": round(acc_lgb, 2),
                "weighted_f1": round(wf1_lgb, 2),
                "macro_f1": round(mf1_lgb, 2),
                "fit_time_seconds": round(time_lgb_fit, 2)
            }
        },
        "timing": {
            "training_time_seconds": round(champion_fit_time, 2),
            "testing_time_seconds": round(champion_pred_time, 2),
            "per_sample_latency_ms": round(per_sample_latency_ms, 3)
        },
        "per_class_performance": per_class_performance,
        "feature_importance_ranking": feature_importance_ranking,
        "confusion_matrix": conf_matrix
    }

    with open(eval_path, "w") as f:
        json.dump(eval_results, f, indent=2)

    print("✓ All Production Artifacts Saved Successfully!")

    # Summary Output
    print("\n" + "=" * 85)
    print("                    FINAL CHAMPION MODEL PERFORMANCE")
    print("=" * 85)
    print(f"Algorithm:              {champion_name} ({champion_algo})")
    print(f"Overall Accuracy:       {champion_acc:.2f}% (Baseline: 55.07% -> +{champion_acc - 55.07:.2f}%)")
    print(f"Macro-F1 Score:         {champion_mf1:.2f}%")
    print(f"Weighted-F1 Score:      {champion_wf1:.2f}%")
    print(f"Macro Precision:        {macro_precision:.2f}%")
    print(f"Weighted Precision:     {weighted_precision:.2f}%")
    print(f"Macro Recall:           {macro_recall:.2f}%")
    print(f"Weighted Recall:        {weighted_recall:.2f}%")
    print(f"Inference Latency:      {per_sample_latency_ms:.3f} ms/packet")
    print("-" * 85)
    print("Top 10 Feature Importances:")
    for feat in feature_importance_ranking[:10]:
        print(f"  #{feat['rank']:2d} {feat['feature']:25s}: {feat['importance_pct']:5.2f}%")
    print("-" * 85)
    print("Per-Class Sample Performance (First 8 Classes):")
    for pc in per_class_performance[:8]:
        print(f"  Class {pc['class_id']:2d} ({pc['class_name'][:28]:28s}): P={pc['precision']:5.1f}% | R={pc['recall']:5.1f}% | F1={pc['f1_score']:5.1f}%")
    print("=" * 85)


if __name__ == "__main__":
    main()
