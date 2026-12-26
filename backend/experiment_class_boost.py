import time
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
RANDOM_SEED = 42
TOTAL_DATASET_RECORDS = 3_194_808

GROUND_TRUTH_COUNTS = {
    0: 1900539, 1: 43653, 2: 43567, 3: 43857, 4: 42575,
    5: 41925, 6: 44359, 7: 42258, 8: 42583, 9: 42790,
    10: 43264, 11: 44337, 12: 43118, 13: 131305, 14: 126724,
    15: 129270, 16: 175391, 17: 44310, 18: 86883, 19: 82100
}

def load_stratified(sample_size=150_000):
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
    frac = (sample_size / TOTAL_DATASET_RECORDS) * 1.15
    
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

def build_enhanced_features(df):
    f = df.copy()
    eps = 1e-6
    
    # 1. Raw kinematic magnitudes
    f["speed_mag"] = np.sqrt(f["spdx"]**2 + f["spdy"]**2 + f["spdz"]**2)
    f["accel_mag"] = np.sqrt(f["aclx"]**2 + f["acly"]**2 + f["aclz"]**2)
    f["pos_noise_mag"] = np.sqrt(f["posx_n"]**2 + f["posy_n"]**2 + f["posz_n"]**2)
    f["spd_noise_mag"] = np.sqrt(f["spdx_n"]**2 + f["spdy_n"]**2 + f["spdz_n"]**2)
    f["acl_noise_mag"] = np.sqrt(f["aclx_n"]**2 + f["acly_n"]**2 + f["aclz_n"]**2)
    f["hed_noise_mag"] = np.sqrt(f["hedx_n"]**2 + f["hedy_n"]**2 + f["hedz_n"]**2)
    
    # 2. Vector Angles & Alignments
    v_norm = np.maximum(f["speed_mag"], eps)
    h_norm = np.maximum(np.sqrt(f["hedx"]**2 + f["hedy"]**2), eps)
    a_norm = np.maximum(f["accel_mag"], eps)
    
    f["hed_spd_cos"] = (f["spdx"]*f["hedx"] + f["spdy"]*f["hedy"]) / (v_norm * h_norm)
    f["hed_spd_sin"] = np.abs(f["spdx"]*f["hedy"] - f["spdy"]*f["hedx"]) / (v_norm * h_norm)
    
    f["theta_hed"] = np.arctan2(f["hedy"], f["hedx"])
    f["theta_spd"] = np.arctan2(f["spdy"], f["spdx"])
    angle_diff = np.abs(f["theta_hed"] - f["theta_spd"])
    f["angle_diff"] = np.where(angle_diff > np.pi, 2*np.pi - angle_diff, angle_diff)
    
    # Target Class 17: Heading Spoofing indicators
    f["is_transverse_heading"] = ((f["hed_spd_cos"] < 0.5) & (f["speed_mag"] > 2.0)).astype(float)
    f["is_reverse_motion"] = ((f["hed_spd_cos"] < -0.3) & (f["speed_mag"] > 2.0)).astype(float)
    f["heading_divergence_deg"] = f["angle_diff"] * (180.0 / np.pi)
    
    # Acceleration alignment
    f["vel_acc_cos"] = (f["spdx"]*f["aclx"] + f["spdy"]*f["acly"]) / (v_norm * a_norm)
    f["accel_tangential"] = (f["spdx"]*f["aclx"] + f["spdy"]*f["acly"]) / v_norm
    f["accel_normal"] = np.abs(f["spdx"]*f["acly"] - f["spdy"]*f["aclx"]) / v_norm
    
    # Target Class 10 & 19: Kinematic Outliers & Disruption
    f["curvature_proxy"] = f["accel_normal"] / (v_norm**2 + 0.1)
    f["kinetic_energy"] = 0.5 * (f["speed_mag"]**2)
    f["power_proxy"] = f["spdx"]*f["aclx"] + f["spdy"]*f["acly"]
    f["kinematic_disruption_index"] = (f["accel_normal"] + np.abs(f["accel_tangential"])) / (v_norm + 0.1)
    f["accel_to_speed"] = f["accel_mag"] / (v_norm + 0.5)
    f["is_accel_outlier"] = (f["accel_mag"] > 7.5).astype(float)
    f["is_extreme_accel_outlier"] = (f["accel_mag"] > 12.0).astype(float)
    
    # Spatial Geometry & Target Class 15 (Sybil Grid Pattern)
    f["dist_center"] = np.sqrt((f["posx"] - 750.0)**2 + (f["posy"] - 750.0)**2)
    f["pos_ratio_xy"] = f["posx"] / (np.abs(f["posy"]) + 1.0)
    
    f["grid_mod_20_x"] = np.mod(f["posx"], 20.0)
    f["grid_mod_20_y"] = np.mod(f["posy"], 20.0)
    f["grid_mod_25_x"] = np.mod(f["posx"], 25.0)
    f["grid_mod_25_y"] = np.mod(f["posy"], 25.0)
    f["grid_mod_50_x"] = np.mod(f["posx"], 50.0)
    f["grid_mod_50_y"] = np.mod(f["posy"], 50.0)
    f["grid_mod_100_x"] = np.mod(f["posx"], 100.0)
    f["grid_mod_100_y"] = np.mod(f["posy"], 100.0)
    # Sinusoidal periodic grid resonance (vanishes on grid nodes)
    f["grid_sin_50"] = np.sin(np.pi * f["posx"] / 50.0)**2 + np.sin(np.pi * f["posy"] / 50.0)**2
    f["grid_sin_25"] = np.sin(np.pi * f["posx"] / 25.0)**2 + np.sin(np.pi * f["posy"] / 25.0)**2
    
    # Noise to Signal Ratios
    f["pos_to_noise"] = f["pos_noise_mag"] / (v_norm + 0.1)
    f["spd_to_noise"] = f["spd_noise_mag"] / (v_norm + 0.1)
    f["acl_to_noise"] = f["acl_noise_mag"] / (a_norm + 0.01)
    f["pos_noise_ratio"] = f["posx_n"] / (np.abs(f["posy_n"]) + 0.01)
    
    # Physical Threshold Booleans
    f["is_extreme_speed"] = (f["speed_mag"] > 35.0).astype(float)
    f["is_stopped"] = (f["speed_mag"] < 0.5).astype(float)
    f["is_high_heading_drift"] = (f["angle_diff"] > 1.2).astype(float)
    f["is_physically_impossible_turn"] = (f["curvature_proxy"] > 0.5).astype(float)
    
    return f

def test():
    df = load_stratified(150_000)
    y = df["class"].values
    df_raw = df.drop(columns=["sender", "senderPseudo", "messageID", "sendTime", "class"])
    
    df_feat = build_enhanced_features(df_raw)
    feature_names = df_feat.columns.tolist()
    print(f"Engineered {len(feature_names)} features.")
    
    X = df_feat.values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )
    
    # Compute power-law class weights (e.g. power p=0.35 to avoid destroying Class 0)
    classes, counts = np.unique(y_train, return_counts=True)
    total_samples = len(y_train)
    n_classes = len(classes)
    
    for p in [0.0, 0.25, 0.35, 0.45]:
        print(f"\n--- Testing Class Weight Power p={p:.2f} ---")
        if p == 0.0:
            weights_dict = None
        else:
            weights_dict = {}
            for c, cnt in zip(classes, counts):
                w = (total_samples / (n_classes * cnt)) ** p
                weights_dict[c] = float(w)
            # Normalize so mean weight is 1.0
            mean_w = np.mean(list(weights_dict.values()))
            weights_dict = {c: w / mean_w for c, w in weights_dict.items()}
            print(f"  Class 0 weight: {weights_dict[0]:.3f} | Minority class weight: {weights_dict[1]:.3f}")
            
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=350,
            learning_rate=0.08,
            num_leaves=127,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight=weights_dict,
            objective="multiclass",
            num_class=20,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1
        )
        t0 = time.time()
        lgb_clf.fit(X_train, y_train)
        fit_time = time.time() - t0
        
        y_pred = lgb_clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        wf1 = f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100
        mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0) * 100
        c0_rec = recall_score(y_test == 0, y_pred == 0) * 100
        c0_prec = precision_score(y_test == 0, y_pred == 0, zero_division=0) * 100
        
        # Check minority classes average recall (classes 1-19)
        rec_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        minority_recalls = [rec_report[str(c)]["recall"] * 100 for c in range(1, 20) if str(c) in rec_report]
        avg_min_rec = np.mean(minority_recalls)
        
        print(f"  Fit: {fit_time:.1f}s | Acc: {acc:.2f}% | Weighted F1: {wf1:.2f}% | Macro F1: {mf1:.2f}%")
        print(f"  Class 0 (Normal) -> Recall: {c0_rec:.2f}%, Precision: {c0_prec:.2f}%")
        print(f"  Minority Attacks (1-19) -> Mean Recall: {avg_min_rec:.2f}%")

if __name__ == "__main__":
    test()
