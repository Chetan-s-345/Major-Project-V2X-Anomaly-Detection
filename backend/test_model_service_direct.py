import sys
import os
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.model_service import model_service
from app.services.feature_engineering import FEATURE_NAMES

def test_service():
    print("=" * 70)
    print("Testing ModelService with Champion Model & 79 Causal Features")
    print("=" * 70)
    
    # 1. Status check
    status = model_service.get_status()
    print("Status:", json.dumps(status, indent=2))
    assert status["is_ready"] is True
    assert status["features_count"] == 79
    assert status["overall_accuracy_pct"] >= 94.0
    print("✓ Status verified!")

    # 2. Metrics check
    metrics = model_service.get_metrics()
    print("\nMetrics Summary:")
    print("  Model:", metrics.get("model_name"))
    print("  Accuracy:", metrics.get("metrics", {}).get("accuracy"), "%")
    print("  Weighted F1:", metrics.get("metrics", {}).get("weighted_f1"), "%")
    print("  Macro F1:", metrics.get("metrics", {}).get("macro_f1"), "%")
    print("  Confusion Matrix Shape:", len(metrics.get("confusion_matrix", [])), "x", len(metrics.get("confusion_matrix", [])[0]))
    print("  Feature Importance Items:", len(metrics.get("feature_importance_ranking", [])))
    print("  Binary Summary:", metrics.get("binary_summary"))
    assert len(metrics.get("confusion_matrix", [])) == 20
    assert len(metrics.get("feature_importance_ranking", [])) == 79
    print("✓ Metrics verified!")

    # 3. Predict Normal BSM (consistent 1.0s cruising step matching VeReMi kinematics)
    normal_bsm = {
        "vehicle_id": "0xTEST-NORMAL",
        "type": 4.0,
        "posx": 550.0, "posy": 550.0, "posz": 0.0,
        "posx_n": 3.48, "posy_n": 3.47, "posz_n": 0.0,
        "spdx": 19.4, "spdy": 0.2, "spdz": 0.0,
        "spdx_n": 0.004, "spdy_n": 0.004, "spdz_n": 0.0,
        "aclx": 0.2, "acly": 0.0, "aclz": 0.0,
        "aclx_n": 0.0005, "acly_n": 0.0005, "aclz_n": 0.0,
        "hedx": 0.9999, "hedy": 0.01, "hedz": 0.0,
        "hedx_n": 2.5, "hedy_n": 2.1, "hedz_n": 0.0,
        "dt": 1.0, "dx": 19.4, "dy": 0.2, "dvx": 0.2, "dvy": 0.0,
        "use_history": False
    }
    pred_normal = model_service.predict_single(normal_bsm)
    print("\nNormal BSM Prediction:")
    print(f"  Class ID: {pred_normal['predicted_class_id']} ({pred_normal['class_name']})")
    print(f"  Is Malicious: {pred_normal['is_malicious']}")
    print(f"  Confidence: {pred_normal['confidence_pct']}%")
    print(f"  Anomaly Score: {pred_normal['anomaly_score']}")
    print(f"  Latency: {pred_normal['inference_latency_ms']} ms")
    assert pred_normal["predicted_class_id"] == 0, f"Expected 0, got {pred_normal['predicted_class_id']}"
    assert pred_normal["is_malicious"] is False
    print("✓ Normal packet verified!")

    # 4. Predict Attack BSM (Class 17: Heading Spoofing - heading vector divorced from speed)
    heading_attack_bsm = {
        "vehicle_id": "0xATTACK-HED-SPOOF",
        "type": 2.0,
        "posx": 750.2, "posy": 620.1, "posz": 0.0,
        "posx_n": 1.78, "posy_n": 2.05, "posz_n": 0.0,
        "spdx": 25.0, "spdy": 0.0, "spdz": 0.0,
        "spdx_n": 0.005, "spdy_n": 0.005, "spdz_n": 0.0,
        "aclx": 0.0, "acly": 0.0, "aclz": 0.0,
        "aclx_n": 0.0001, "acly_n": 0.0001, "aclz_n": 0.0,
        "hedx": 0.0, "hedy": 1.0, "hedz": 0.0, # Perpendicular heading!
        "hedx_n": 0.05, "hedy_n": 0.05, "hedz_n": 0.0
    }
    pred_attack = model_service.predict_single(heading_attack_bsm)
    print("\nHeading Attack BSM Prediction:")
    print(f"  Class ID: {pred_attack['predicted_class_id']} ({pred_attack['class_name']})")
    print(f"  Is Malicious: {pred_attack['is_malicious']}")
    print(f"  Confidence: {pred_attack['confidence_pct']}%")
    print(f"  Anomaly Score: {pred_attack['anomaly_score']}")
    print(f"  Latency: {pred_attack['inference_latency_ms']} ms")
    assert pred_attack["is_malicious"] is True
    assert pred_attack["predicted_class_id"] != 0
    print(f"✓ Heading Attack correctly flagged as malicious Class {pred_attack['predicted_class_id']}!")

    # 5. Predict Batch
    batch_res = model_service.predict_batch([normal_bsm, heading_attack_bsm])
    print("\nBatch Prediction:")
    print(f"  Total: {batch_res['total_packets']} | Normal: {batch_res['normal_packets']} | Malicious: {batch_res['malicious_packets']}")
    print(f"  Avg Latency per sample: {batch_res['avg_latency_per_sample_ms']} ms")
    print(f"  Throughput: {batch_res['throughput_samples_per_second']} samples/sec")
    assert batch_res["total_packets"] == 2
    assert batch_res["normal_packets"] == 1
    assert batch_res["malicious_packets"] == 1
    print("✓ Batch prediction verified!")

    print("\nALL TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_service()
