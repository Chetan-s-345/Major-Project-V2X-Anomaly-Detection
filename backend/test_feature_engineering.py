"""
V2X SENTINEL AI - Feature Engineering & Dual-Model Benchmark Experiment
(Experiment Only — Does NOT overwrite backend/models/ production artifacts)

Improvements over single-packet stratified prototype:
1. Whole-sender deterministic hash sampling across the full 3.19M VeReMi dataset
   so vehicle trajectories remain intact.
2. Uses 71 causal kinematic + per-pseudonym trajectory consistency features
   (dx - vx*dt, dv - a*dt, dt, rolling motion variance) from feature_engineering.py.
3. Strict GroupShuffleSplit by `sender` (zero vehicles shared between train & test).
4. Explicit data leakage & exact-duplicate overlap verification.
5. Prints LightGBM vs Random Forest metrics, fit/predict timing, 20x20 confusion matrix,
   per-class performance, and weakest attack classes.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.feature_engineering import FEATURE_NAMES, engineer_features_df

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
RANDOM_SEED = 42
BASELINE_ACCURACY = 80.76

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
    16: "Sybil Attack (Random Footprint)",
    17: "Heading / Yaw Spoofing",
    18: "Position Sudden Leap",
    19: "Acceleration Outlier",
}


def load_whole_sender_sample(hash_threshold: int = 100) -> pd.DataFrame:
    """Deterministic Knuth multiplicative hash sampling on sender ID across all 3.19M rows."""
    t0 = time.time()
    chunks = []
    for chunk in pd.read_csv(DATASET_PATH, chunksize=350_000, low_memory=True):
        hashed = ((chunk["sender"].astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(16)) % np.uint64(1000)
        sub = chunk[hashed < hash_threshold]
        if len(sub) > 0:
            chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)
    print(f"Loaded {len(df):,} intact-trajectory rows ({df['sender'].nunique():,} senders) in {time.time() - t0:.2f}s.")
    return df


def verify_zero_leakage(feature_names, train_senders, test_senders, X_train, X_test, y_train, y_test):
    print("\n=== DATA LEAKAGE & SPLIT INTEGRITY AUDIT ===")
    forbidden = {"sender", "senderPseudo", "messageID", "sendTime", "class", "target", "label"}
    leaked_cols = forbidden & set(feature_names)
    assert len(leaked_cols) == 0, f"Forbidden leakage columns in features: {leaked_cols}"
    print(f"1. Forbidden ID/Time/Target Columns in Features: {len(leaked_cols)} (PASS)")

    sender_overlap = train_senders & test_senders
    assert len(sender_overlap) == 0, f"Sender overlap across splits: {len(sender_overlap)}"
    print(f"2. Sender Overlap Between Train & Test Splits: {len(sender_overlap)} senders (Train={len(train_senders):,}, Test={len(test_senders):,}) (PASS)")

    train_classes = len(np.unique(y_train))
    test_classes = len(np.unique(y_test))
    assert train_classes == 20 and test_classes == 20, f"Expected 20 classes, got train={train_classes}, test={test_classes}"
    print(f"3. Independent Split Class Coverage: Train={train_classes}/20, Test={test_classes}/20 (PASS)")

    # Check exact rounded-row duplicates across train/test (first 16 raw kinematic dims)
    train_hashes = set(map(bytes, np.round(X_train[:, :16], 4)))
    test_raw_tuples = [bytes(r) for r in np.round(X_test[:, :16], 4)]
    dup_overlap = sum(1 for h in test_raw_tuples if h in train_hashes)
    print(f"4. Exact Kinematic Feature Vector Overlap Across Splits: {dup_overlap:,} / {len(X_test):,} ({dup_overlap/len(X_test)*100:.2f}%)")


def test():
    print("=" * 90)
    print("  V2X SENTINEL AI - EXPERIMENTAL BENCHMARK (NO PRODUCTION MODEL OVERWRITE)")
    print("=" * 90)

    df = load_whole_sender_sample(hash_threshold=100)
    t_feat = time.time()
    X_df = engineer_features_df(df)
    y = X_df.attrs["y"]
    groups = X_df.attrs["sender"]
    feature_names = X_df.columns.tolist()
    assert feature_names == FEATURE_NAMES
    print(f"Engineered {len(feature_names)} causal kinematic-trajectory features in {time.time() - t_feat:.2f}s.")

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(X_df, y, groups=groups))

    X_train, X_test = X_df.values[train_idx], X_df.values[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    train_senders = set(groups[train_idx])
    test_senders = set(groups[test_idx])

    verify_zero_leakage(feature_names, train_senders, test_senders, X_train, X_test, y_train, y_test)

    # Fit scaler strictly on Train set only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"\nTrain set: {len(X_train):,} packets | Test set: {len(X_test):,} packets (Independent unseen senders)")

    # [MODEL 1] LightGBM Classifier
    print("\n[MODEL 1] Training LightGBM Classifier (400 trees, lr=0.07, num_leaves=127)...")
    t0 = time.time()
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.07,
        num_leaves=127,
        max_depth=18,
        min_child_samples=20,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multiclass",
        num_class=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_clf.fit(X_train_scaled, y_train)
    fit_time_lgb = time.time() - t0

    t1 = time.time()
    y_pred_lgb = lgb_clf.predict(X_test_scaled)
    pred_time_lgb = time.time() - t1

    acc_lgb = accuracy_score(y_test, y_pred_lgb) * 100
    wf1_lgb = f1_score(y_test, y_pred_lgb, average="weighted", zero_division=0) * 100
    mf1_lgb = f1_score(y_test, y_pred_lgb, average="macro", zero_division=0) * 100

    print(f"✓ LightGBM Fit: {fit_time_lgb:.2f}s | Predict ({len(X_test):,} rows): {pred_time_lgb:.3f}s ({pred_time_lgb/len(X_test)*1000:.4f} ms/pkt)")
    print(f"  Accuracy:    {acc_lgb:.2f}% (vs 80.76% baseline: {acc_lgb - BASELINE_ACCURACY:+.2f}%)")
    print(f"  Weighted F1: {wf1_lgb:.2f}%")
    print(f"  Macro F1:    {mf1_lgb:.2f}%")

    # [MODEL 2] Random Forest Classifier
    print("\n[MODEL 2] Training Random Forest Classifier (200 trees, max_depth=30, balanced_subsample)...")
    t0 = time.time()
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        max_depth=30,
        min_samples_split=3,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_clf.fit(X_train_scaled, y_train)
    fit_time_rf = time.time() - t0

    t1 = time.time()
    y_pred_rf = rf_clf.predict(X_test_scaled)
    pred_time_rf = time.time() - t1

    acc_rf = accuracy_score(y_test, y_pred_rf) * 100
    wf1_rf = f1_score(y_test, y_pred_rf, average="weighted", zero_division=0) * 100
    mf1_rf = f1_score(y_test, y_pred_rf, average="macro", zero_division=0) * 100

    print(f"✓ Random Forest Fit: {fit_time_rf:.2f}s | Predict ({len(X_test):,} rows): {pred_time_rf:.3f}s ({pred_time_rf/len(X_test)*1000:.4f} ms/pkt)")
    print(f"  Accuracy:    {acc_rf:.2f}% (vs 80.76% baseline: {acc_rf - BASELINE_ACCURACY:+.2f}%)")
    print(f"  Weighted F1: {wf1_rf:.2f}%")
    print(f"  Macro F1:    {mf1_rf:.2f}%")

    # Select Best Model for Confusion Matrix & Weak-Class Diagnostics
    if acc_lgb >= acc_rf:
        best_name = "LightGBM"
        best_pred = y_pred_lgb
    else:
        best_name = "Random Forest"
        best_pred = y_pred_rf

    print(f"\n=== {best_name.upper()} 20x20 CONFUSION MATRIX (Rows=Actual C0..C19, Cols=Predicted C0..C19) ===")
    cm = confusion_matrix(y_test, best_pred, labels=list(range(20)))
    header = "A\\P  " + " ".join(f"{c:>5d}" for c in range(20))
    print(header)
    for r in range(20):
        print(f"C{r:<2d}: " + " ".join(f"{cm[r, c]:>5d}" for c in range(20)))

    print(f"\n=== PER-CLASS PERFORMANCE & WEAKEST ATTACK CLASSES ({best_name}) ===")
    report_lgb = classification_report(y_test, y_pred_lgb, output_dict=True, zero_division=0)
    report_rf = classification_report(y_test, y_pred_rf, output_dict=True, zero_division=0)
    report_best = report_lgb if best_name == "LightGBM" else report_rf

    class_rows = []
    for c in range(20):
        rec_b = report_best.get(str(c), {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        rec_l = report_lgb.get(str(c), {"recall": 0, "f1-score": 0})
        rec_r = report_rf.get(str(c), {"recall": 0, "f1-score": 0})
        class_rows.append({
            "c": c,
            "name": VEREMI_ATTACK_NAMES[c],
            "p": rec_b["precision"] * 100,
            "r": rec_b["recall"] * 100,
            "f1": rec_b["f1-score"] * 100,
            "support": int(rec_b["support"]),
            "lgb_r": rec_l["recall"] * 100,
            "rf_r": rec_r["recall"] * 100,
        })

    print(f"{'Class':5s} | {'Attack Name':30s} | {'Supp':6s} | {'Prec%':6s} | {'Rec%':6s} | {'F1%':6s} | {'LGB Rec':7s} | {'RF Rec':7s}")
    print("-" * 92)
    for row in class_rows:
        print(f"C{row['c']:<4d} | {row['name'][:30]:30s} | {row['support']:6d} | {row['p']:6.2f} | {row['r']:6.2f} | {row['f1']:6.2f} | {row['lgb_r']:6.2f}% | {row['rf_r']:6.2f}%")

    weakest = sorted([r for r in class_rows if r["c"] != 0], key=lambda x: x["f1"])[:6]
    print("\n=== TOP 6 WEAKEST ATTACK CLASSES (Sorted by F1-Score) ===")
    for w in weakest:
        row_cm = cm[w["c"]]
        tot = np.sum(row_cm)
        top_conf = sorted([(idx, row_cm[idx]) for idx in range(20) if idx != w["c"] and row_cm[idx] > 0], key=lambda t: -t[1])[:2]
        conf_str = ", ".join(f"C{idx} ({cnt}/{tot}={cnt/tot*100:.1f}%)" for idx, cnt in top_conf)
        print(f"  C{w['c']:2d} ({w['name']:30s}): F1={w['f1']:5.2f}%, Recall={w['r']:5.2f}%, Prec={w['p']:5.2f}% | Top Confusion: {conf_str}")


if __name__ == "__main__":
    test()
