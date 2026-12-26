import os
import sys
import time
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import lightgbm as lgb
import xgboost as xgb

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
RANDOM_SEED = 42
TARGET_SAMPLE_SIZE = 120_000
TOTAL_DATASET_RECORDS = 3_194_808

GROUND_TRUTH_COUNTS = {
    0: 1900539, 1: 43653, 2: 43567, 3: 43857, 4: 42575,
    5: 41925, 6: 44359, 7: 42258, 8: 42583, 9: 42790,
    10: 43264, 11: 44337, 12: 43118, 13: 131305, 14: 126724,
    15: 129270, 16: 175391, 17: 44310, 18: 86883, 19: 82100
}

def load_stratified_dataset(sample_size=300_000):
    print(f"Loading stratified sample of {sample_size:,} records from full CSV...")
    t0 = time.time()
    
    target_per_class = {}
    running = 0
    for c, cnt in GROUND_TRUTH_COUNTS.items():
        q = int(round(sample_size * (cnt / TOTAL_DATASET_RECORDS)))
        target_per_class[c] = q
        running += q
    target_per_class[0] += (sample_size - running)
    
    chunk_size = 250_000
    candidate_chunks = []
    frac = (sample_size / TOTAL_DATASET_RECORDS) * 1.10
    
    for chunk_idx, chunk in enumerate(pd.read_csv(DATASET_PATH, chunksize=chunk_size, low_memory=True)):
        sampled_chunk = chunk.sample(frac=frac, random_state=RANDOM_SEED + chunk_idx)
        candidate_chunks.append(sampled_chunk)
        
    df_pool = pd.concat(candidate_chunks, ignore_index=True)
    
    stratified_list = []
    for c, target_n in target_per_class.items():
        class_pool = df_pool[df_pool["class"] == c]
        if len(class_pool) < target_n:
            stratified_list.append(class_pool)
        else:
            stratified_list.append(class_pool.sample(n=target_n, random_state=RANDOM_SEED))
            
    df_strat = pd.concat(stratified_list, ignore_index=True)
    df_strat = df_strat.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"Loaded {len(df_strat):,} stratified rows in {time.time() - t0:.2f}s.")
    return df_strat

def engineer_features(df: pd.DataFrame, include_advanced=True):
    df_f = df.copy()
    
    # Baseline physical magnitudes
    df_f["speed_mag"] = np.sqrt(df_f["spdx"]**2 + df_f["spdy"]**2 + df_f["spdz"]**2)
    df_f["accel_mag"] = np.sqrt(df_f["aclx"]**2 + df_f["acly"]**2 + df_f["aclz"]**2)
    df_f["pos_noise_mag"] = np.sqrt(df_f["posx_n"]**2 + df_f["posy_n"]**2 + df_f["posz_n"]**2)
    df_f["spd_noise_mag"] = np.sqrt(df_f["spdx_n"]**2 + df_f["spdy_n"]**2 + df_f["spdz_n"]**2)
    df_f["acl_noise_mag"] = np.sqrt(df_f["aclx_n"]**2 + df_f["acly_n"]**2 + df_f["aclz_n"]**2)
    df_f["hed_noise_mag"] = np.sqrt(df_f["hedx_n"]**2 + df_f["hedy_n"]**2 + df_f["hedz_n"]**2)
    
    if include_advanced:
        eps = 1e-5
        # 1. Cosine similarity between velocity vector and heading vector
        v_norm = np.maximum(df_f["speed_mag"], eps)
        h_norm = np.maximum(np.sqrt(df_f["hedx"]**2 + df_f["hedy"]**2), eps)
        df_f["hed_spd_cos"] = (df_f["spdx"]*df_f["hedx"] + df_f["spdy"]*df_f["hedy"]) / (v_norm * h_norm)
        
        # 2. Angle difference magnitude between heading and speed
        df_f["hed_spd_sin"] = np.abs(df_f["spdx"]*df_f["hedy"] - df_f["spdy"]*df_f["hedx"]) / (v_norm * h_norm)
        
        # 3. Tangential acceleration (acceleration component along velocity direction)
        df_f["accel_tangential"] = (df_f["spdx"]*df_f["aclx"] + df_f["spdy"]*df_f["acly"]) / v_norm
        
        # 4. Normal/Lateral acceleration (centripetal force component)
        df_f["accel_normal"] = np.abs(df_f["spdx"]*df_f["acly"] - df_f["spdy"]*df_f["aclx"]) / v_norm
        
        # 5. Position distance from origin (road network coordinate frame)
        df_f["pos_dist"] = np.sqrt(df_f["posx"]**2 + df_f["posy"]**2)
        
        # 6. Relative noise ratios
        df_f["spd_noise_ratio"] = df_f["spd_noise_mag"] / (v_norm + 0.1)
        df_f["pos_noise_ratio"] = df_f["pos_noise_mag"] / (v_norm + 0.1)
        
        # 7. Physical plausibility thresholds
        df_f["is_accel_extreme"] = (df_f["accel_mag"] > 8.0).astype(float)
        df_f["is_speed_extreme"] = (df_f["speed_mag"] > 35.0).astype(float)
        
    return df_f

def main():
    print("=" * 80)
    print("      V2X SENTINEL AI - SYSTEMATIC MODEL OPTIMIZATION BENCHMARK")
    print("=" * 80)
    
    df = load_stratified_dataset(TARGET_SAMPLE_SIZE)
    
    LEAKAGE_COLS = ["sender", "senderPseudo", "messageID", "sendTime", "class"]
    y = df["class"].values
    df_raw = df.drop(columns=LEAKAGE_COLS)
    
    # 1. Prepare Features
    print("\n[PREPARATION] Generating Feature Sets...")
    df_feat_baseline = engineer_features(df_raw, include_advanced=False)
    df_feat_advanced = engineer_features(df_raw, include_advanced=True)
    
    print(f"  Baseline Feature Set: {len(df_feat_baseline.columns)} features")
    print(f"  Advanced Feature Set: {len(df_feat_advanced.columns)} features")
    
    # Split into 80% Train, 20% Test (Held-out, strictly leak-free)
    # Further split Train into 80% Train-Val (64% of total) and 20% Val (16% of total) for model selection
    X_train_full_b, X_test_b, y_train_full, y_test = train_test_split(
        df_feat_baseline.values, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )
    X_train_full_adv, X_test_adv = train_test_split(
        df_feat_advanced.values, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )[0:2]
    
    # Validation split from training set for tuning
    X_tr_b, X_val_b, y_tr, y_val = train_test_split(
        X_train_full_b, y_train_full, test_size=0.20, stratify=y_train_full, random_state=RANDOM_SEED
    )
    X_tr_adv, X_val_adv = train_test_split(
        X_train_full_adv, y_train_full, test_size=0.20, stratify=y_train_full, random_state=RANDOM_SEED
    )[0:2]
    
    print(f"  Train Sub-set: {len(X_tr_b):,} | Validation Sub-set: {len(X_val_b):,} | Held-Out Test: {len(X_test_b):,}")
    
    results = []
    
    def evaluate_model(name, model, X_train, y_train, X_val, y_val):
        print(f"\n--- Running Experiment: {name} ---")
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_time = time.time() - t0
        
        t1 = time.time()
        y_pred = model.predict(X_val)
        pred_time = time.time() - t1
        
        acc = accuracy_score(y_val, y_pred) * 100
        wf1 = f1_score(y_val, y_pred, average="weighted", zero_division=0) * 100
        mf1 = f1_score(y_val, y_pred, average="macro", zero_division=0) * 100
        prec = precision_score(y_val, y_pred, average="weighted", zero_division=0) * 100
        rec = recall_score(y_val, y_pred, average="weighted", zero_division=0) * 100
        
        # Check Class 0 (Normal BSM) recall
        cm = confusion_matrix(y_val, y_pred, labels=list(range(20)))
        class_0_rec = (cm[0, 0] / cm[0].sum()) * 100
        
        print(f"  Fit Time: {fit_time:.2f}s | Predict Time: {pred_time:.3f}s")
        print(f"  Accuracy:      {acc:.2f}%")
        print(f"  Weighted F1:   {wf1:.2f}%")
        print(f"  Macro F1:      {mf1:.2f}%")
        print(f"  Weighted Prec: {prec:.2f}%")
        print(f"  Class 0 Recall: {class_0_rec:.2f}% ({cm[0, 0]}/{cm[0].sum()})")
        
        res = {
            "name": name,
            "accuracy": acc,
            "weighted_f1": wf1,
            "macro_f1": mf1,
            "class_0_recall": class_0_rec,
            "fit_time": fit_time,
            "pred_time": pred_time
        }
        results.append(res)
        return res

    # Experiment 1: Baseline RF (balanced class weights, 31 features)
    rf_baseline = RandomForestClassifier(
        n_estimators=100, class_weight="balanced", max_depth=24, n_jobs=-1, random_state=RANDOM_SEED
    )
    evaluate_model("1. RF Baseline (class_weight='balanced')", rf_baseline, X_tr_b, y_tr, X_val_b, y_val)

    # Experiment 2: RF with natural class weights (class_weight=None)
    rf_natural = RandomForestClassifier(
        n_estimators=100, class_weight=None, max_depth=24, n_jobs=-1, random_state=RANDOM_SEED
    )
    evaluate_model("2. RF Natural (class_weight=None, 31 feats)", rf_natural, X_tr_b, y_tr, X_val_b, y_val)

    # Experiment 3: RF with balanced_subsample
    rf_subsample = RandomForestClassifier(
        n_estimators=100, class_weight="balanced_subsample", max_depth=24, n_jobs=-1, random_state=RANDOM_SEED
    )
    evaluate_model("3. RF (class_weight='balanced_subsample')", rf_subsample, X_tr_b, y_tr, X_val_b, y_val)

    # Experiment 4: RF with Advanced Engineered Features & Natural Weights
    rf_adv = RandomForestClassifier(
        n_estimators=100, class_weight=None, max_depth=26, n_jobs=-1, random_state=RANDOM_SEED
    )
    evaluate_model("4. RF + Advanced Features (class_weight=None)", rf_adv, X_tr_adv, y_tr, X_val_adv, y_val)

    # Experiment 5: HistGradientBoostingClassifier (native fast boosting)
    hgb = HistGradientBoostingClassifier(
        max_iter=150, max_depth=16, learning_rate=0.1, random_state=RANDOM_SEED
    )
    evaluate_model("5. HistGradientBoosting (31 feats)", hgb, X_tr_b, y_tr, X_val_b, y_val)

    # Experiment 6: LightGBM Multi-class Classifier
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.1,
        num_leaves=63,
        objective="multiclass",
        num_class=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1
    )
    evaluate_model("6. LightGBM (Advanced Features, 200 trees)", lgbm_model, X_tr_adv, y_tr, X_val_adv, y_val)

    # Experiment 7: LightGBM Deep (300 trees, num_leaves=127)
    lgbm_deep = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.08,
        num_leaves=127,
        objective="multiclass",
        num_class=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1
    )
    evaluate_model("7. LightGBM Deep (300 trees, num_leaves=127)", lgbm_deep, X_tr_adv, y_tr, X_val_adv, y_val)

    # Print Summary Table
    print("\n" + "=" * 80)
    print("                     OPTIMIZATION EXPERIMENT SUMMARY TABLE")
    print("=" * 80)
    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    main()
