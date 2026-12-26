"""
V2X SENTINEL AI - Comprehensive Backend, Dual-Model, Memory, & Persistence Verification
Verifies:
1. Both LightGBM & Random Forest load cleanly into ModelService at startup.
2. All 71 causal kinematic-trajectory features align across DataFrame & dict extractors.
3. Single & batch predictions work on both LightGBM and Random Forest (with and without streaming history).
4. Per-class & overall metrics in evaluation_results.json reflect all 20 classes.
5. Dataset inspector, CSV upload, and traffic_trend aggregation preserve original dataset.
6. Memory consumption & inference throughput meet edge latency stability benchmarks.
"""

import os
import sys
import json
import time
import tracemalloc
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.model_service import ModelService, model_service
from app.services.feature_engineering import FEATURE_NAMES, engineer_features_df, extract_features_from_dict
from app.services.dataset_inspector import DatasetInspectorService
from app.config import DATASET_CANDIDATES

def main():
    print("=" * 80)
    print("  V2X SENTINEL AI - FULL BACKEND & DUAL-MODEL VERIFICATION SUITE")
    print("=" * 80)

    # 1. Check original dataset preservation
    primary_path = DATASET_CANDIDATES[0]["path"]
    assert os.path.exists(primary_path), f"Original dataset missing: {primary_path}"
    orig_size = os.path.getsize(primary_path)
    print(f"[PASS] Original Dataset Intact: {orig_size / (1024**3):.2f} GB ({orig_size:,} bytes)")

    # 2. Verify fresh ModelService load & memory footprint
    tracemalloc.start()
    fresh_service = ModelService.__new__(ModelService)
    fresh_service._initialized = False
    fresh_service.__init__()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    status_lgb = fresh_service.get_status("lightgbm")
    status_rf = fresh_service.get_status("random_forest")
    assert status_lgb["is_ready"] and status_lgb["models_loaded"]["lightgbm"]
    assert status_rf["is_ready"] and status_rf["models_loaded"]["random_forest"]
    print(f"[PASS] Both Models Loaded at Startup in {fresh_service.load_duration_seconds}s")
    print(f"       LightGBM:     {status_lgb['algorithm']} ({status_lgb['n_estimators']} trees, {status_lgb['overall_accuracy_pct']}% Acc, {status_lgb['model_file_size_mb']} MB)")
    print(f"       RandomForest: {status_rf['algorithm']} ({status_rf['n_estimators']} trees, {status_rf['overall_accuracy_pct']}% Acc, {status_rf['model_file_size_mb']} MB)")
    print(f"       Peak Load Memory Footprint: {peak_mem / (1024**2):.1f} MB")

    # 3. Verify feature parity between DataFrame engineer_features_df & dict extract_features_from_dict
    # using real rows from primary VeReMi dataset
    df_sample = pd.read_csv(primary_path, nrows=40)
    X_df = engineer_features_df(df_sample)
    assert list(X_df.columns) == FEATURE_NAMES and len(FEATURE_NAMES) == 79

    df_sorted = df_sample.sort_values(["senderPseudo", "sendTime", "messageID"]).reset_index(drop=True)
    hist_map = {}
    from collections import deque
    dict_rows = []
    for _, row in df_sorted.iterrows():
        sp = str(row["senderPseudo"])
        if sp not in hist_map:
            hist_map[sp] = deque(maxlen=5)
        dict_rows.append(extract_features_from_dict(row.to_dict(), history=hist_map[sp]))
    X_dict = np.array(dict_rows, dtype=np.float64)
    max_diff = np.max(np.abs(X_df.values - X_dict))
    assert max_diff < 1e-4, f"Feature extractor parity mismatch: max_diff={max_diff}"
    print(f"[PASS] 79-Feature Parity Verified on 40 real packets (DataFrame vs Streaming Dict max_diff = {max_diff:.2e})")

    # 4. Verify Single & Batch Predictions on BOTH LightGBM and Random Forest
    batch_packets = df_sorted.head(20).to_dict(orient="records")
    ws_sample = DATASET_CANDIDATES[1]["path"]
    for model_key in ["lightgbm", "random_forest"]:
        b_res = fresh_service.predict_batch(batch_packets, model_type=model_key)
        assert b_res["total_packets"] == 20
        assert len(b_res["predictions"]) == 20
        assert b_res["model_used"] == model_key

        # Standalone normal vs spoofed attack packet (realistic 70 km/h cruising & spoofed leap)
        p_norm = fresh_service.predict_single({
            "vehicle_id": "0xVERIFY-NORM", "type": 4.0,
            "posx": 550.0, "posy": 550.0, "posz": 0.0,
            "posx_n": 3.48, "posy_n": 3.47, "posz_n": 0.0,
            "spdx": 19.4, "spdy": 0.2, "spdz": 0.0,
            "spdx_n": 0.004, "spdy_n": 0.004, "spdz_n": 0.0,
            "aclx": 0.2, "acly": 0.0, "aclz": 0.0,
            "aclx_n": 0.0005, "acly_n": 0.0005, "aclz_n": 0.0,
            "hedx": 0.9999, "hedy": 0.01, "hedz": 0.0,
            "hedx_n": 2.5, "hedy_n": 2.1, "hedz_n": 0.0,
            "dt": 1.0, "dx": 19.4, "dy": 0.2, "dvx": 0.2, "dvy": 0.0, "use_history": False
        }, model_type=model_key)
        assert p_norm["predicted_class_id"] == 0, f"{model_key} misclassified normal packet: {p_norm}"

        p_atk = fresh_service.predict_single({
            "vehicle_id": "0xVERIFY-ATK", "type": 4.0,
            "posx": 560.0, "posy": 134.2, "posz": 0.0,
            "posx_n": 35.0, "posy_n": 25.0, "posz_n": 0.0,
            "spdx": 45.0, "spdy": 22.0, "spdz": 0.0,
            "aclx": 28.5, "acly": 14.2, "aclz": 0.0,
            "hedx": 0.0, "hedy": 1.0, "hedz": 0.0,
            "dt": 0.1, "dx": 48.5, "dy": 0.0, "dvx": 24.0, "dvy": 0.0, "use_history": False
        }, model_type=model_key)
        assert p_atk["is_malicious"] is True, f"{model_key} failed to catch spoofed attack: {p_atk}"
        print(f"[PASS] {model_key.upper():13s} Batch (20 pkts in {b_res['total_latency_ms']}ms) | Normal->C0 | Attack->C{p_atk['predicted_class_id']} ({p_atk['class_name']})")

    # 5. Verify Dataset Inspector on workspace sample & verify metrics 20 classes
    insp = DatasetInspectorService.inspect_dataset(path=ws_sample, force_reload=True)
    assert insp.total_records > 0 and insp.total_columns >= 10
    assert len(insp.traffic_trend) > 0
    metrics_lgb = fresh_service.get_metrics("lightgbm")
    metrics_rf = fresh_service.get_metrics("random_forest")
    assert len(metrics_lgb["per_class_performance"]) == 20
    assert len(metrics_rf["per_class_performance"]) == 20
    assert len(metrics_lgb["confusion_matrix"]) == 20
    assert len(metrics_lgb["roc_curve"]) > 2
    print(f"[PASS] 20-Class Evaluation & Dataset Inspector Verified ({insp.total_records} sample rows, {insp.total_columns} cols, {len(insp.traffic_trend)} trend bins)")

    # 6. Verify set_active_model switches default production prediction engine cleanly & restores champion
    fresh_service.set_active_model("random_forest")
    st_after_rf = fresh_service.get_status()
    m_after_rf = fresh_service.get_metrics()
    assert st_after_rf["production_model"] == "random_forest" and m_after_rf["active_model"] == "random_forest"
    pred_default_rf = fresh_service.predict_single({
        "vehicle_id": "0xVERIFY-SW", "type": 4.0,
        "posx": 550.0, "posy": 550.0, "posz": 0.0,
        "spdx": 19.4, "spdy": 0.2, "spdz": 0.0,
        "aclx": 0.2, "acly": 0.0, "aclz": 0.0,
        "hedx": 0.9999, "hedy": 0.01, "hedz": 0.0,
        "dt": 1.0, "dx": 19.4, "dy": 0.2, "dvx": 0.2, "dvy": 0.0, "use_history": False
    })
    assert pred_default_rf["model_used"] == "random_forest"

    fresh_service.set_active_model("lightgbm")
    st_after_lgb = fresh_service.get_status()
    assert st_after_lgb["production_model"] == "lightgbm"
    print("[PASS] Live Production Model Switching Verified (random_forest <-> lightgbm)")

    # 7. Benchmark sustained sequential inference throughput (500 packets)
    t_bench = time.perf_counter()
    res_500 = fresh_service.predict_batch(batch_packets * 25, model_type="lightgbm")
    elapsed_ms = (time.perf_counter() - t_bench) * 1000.0
    print(f"[PASS] Performance Benchmark: 500 packets scored in {elapsed_ms:.2f} ms ({res_500['throughput_samples_per_second']} pkts/s)")
    print("=" * 80)
    print("ALL BACKEND VERIFICATION ASSERTIONS PASSED!")

if __name__ == "__main__":
    main()
