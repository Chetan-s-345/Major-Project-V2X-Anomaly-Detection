import sys
import asyncio
from pathlib import Path
from httpx import AsyncClient, ASGITransport

backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

from app.main import app

async def main():
    print("=" * 80)
    print("      V2X SENTINEL AI - PHASE 3 ASYNC API TEST SUITE")
    print("=" * 80)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Test Root
        res = await client.get("/")
        assert res.status_code == 200, f"Root failed: {res.status_code}"
        print("✓ [TEST 1] GET / - OK ->", res.json()["message"])

        # 2. Test GET /api/model/status
        res = await client.get("/api/model/status")
        assert res.status_code == 200, f"Status failed: {res.status_code}"
        status_data = res.json()
        assert status_data["status"] == "ready", f"Model not ready: {status_data}"
        assert status_data["n_estimators"] in (200, 400), f"Unexpected estimators count: {status_data['n_estimators']}"
        assert status_data["features_count"] == 79, f"Expected 79 causal features, got {status_data['features_count']}"
        assert status_data["trained_classes_count"] == 20, f"Expected 20 classes, got {status_data['trained_classes_count']}"
        print(f"✓ [TEST 2] GET /api/model/status - OK (Ready, {status_data['n_estimators']} trees, {status_data['trained_classes_count']} classes)")
        print(f"           Model Name: {status_data['model_name']}")
        print(f"           Feature Count: {status_data['features_count']}")

        # 3. Test GET /api/model/metrics
        res = await client.get("/api/model/metrics")
        assert res.status_code == 200, f"Metrics failed: {res.status_code}"
        metrics_data = res.json()
        assert "metrics" in metrics_data, "No metrics key"
        assert "per_class_performance" in metrics_data, "No per_class_performance"
        assert "confusion_matrix" in metrics_data, "No confusion_matrix"
        assert "feature_importance_ranking" in metrics_data, "No feature_importance_ranking"
        print(f"✓ [TEST 3] GET /api/model/metrics - OK (Accuracy: {metrics_data['metrics']['accuracy']}%, Macro-F1: {metrics_data['metrics']['macro_f1']}%)")
        print(f"           Weighted Precision: {metrics_data['metrics']['weighted_precision']}%, Weighted Recall: {metrics_data['metrics']['weighted_recall']}%")
        print(f"           Top Feature: #{metrics_data['feature_importance_ranking'][0]['rank']} {metrics_data['feature_importance_ranking'][0]['feature']} ({metrics_data['feature_importance_ranking'][0]['importance_pct']}%)")
        print(f"           Binary Summary: TN={metrics_data['binary_summary']['true_negative']}, FP={metrics_data['binary_summary']['false_positive']}, FN={metrics_data['binary_summary']['false_negative']}, TP={metrics_data['binary_summary']['true_positive']}")

        # 4. Test POST /api/model/predict with NORMAL BSM
        normal_bsm = {
            "vehicle_id": "0xVEH-NORMAL-01",
            "timestamp": "21:40:02.100",
            "type": 2.0,
            "posx": 3540.2,
            "posy": 5210.8,
            "posz": 0.0,
            "spdx": 22.4,
            "spdy": 0.1,
            "spdz": 0.0,
            "aclx": 0.05,
            "acly": -0.01,
            "aclz": 0.0,
            "hedx": 0.999,
            "hedy": 0.01,
            "hedz": 0.0,
            "posx_n": 3540.21,
            "posy_n": 5210.79,
            "posz_n": 0.0,
            "spdx_n": 22.42,
            "spdy_n": 0.09,
            "spdz_n": 0.0,
            "aclx_n": 0.06,
            "acly_n": -0.02,
            "aclz_n": 0.0,
            "hedx_n": 0.999,
            "hedy_n": 0.011,
            "hedz_n": 0.0
        }
        res = await client.post("/api/model/predict", json=normal_bsm)
        assert res.status_code == 200, f"Normal prediction failed: {res.text}"
        normal_pred = res.json()
        print(f"✓ [TEST 4] POST /api/model/predict (Normal BSM)")
        print(f"           Vehicle:        {normal_pred['vehicle_id']}")
        print(f"           Predicted ID:   Class {normal_pred['predicted_class_id']}")
        print(f"           Class Name:     {normal_pred['class_name']}")
        print(f"           Category:       {normal_pred['category']}")
        print(f"           Severity:       {normal_pred['severity']}")
        print(f"           Is Malicious:   {normal_pred['is_malicious']}")
        print(f"           Confidence:     {normal_pred['confidence_pct']}%")
        print(f"           Anomaly Score:  {normal_pred['anomaly_score']}")
        print(f"           Latency:        {normal_pred['inference_latency_ms']} ms")
        print(f"           Action:         {normal_pred['action']}")

        # 5. Test POST /api/model/predict with ATTACK BSM (Constant Speed Offset / Anomaly)
        attack_bsm = {
            "vehicle_id": "0xROGUE-ATTACK-09",
            "timestamp": "21:40:02.250",
            "type": 2.0,
            "posx": 4200.5,
            "posy": 6120.0,
            "posz": 0.0,
            "spdx": 115.8,  # Extreme velocity anomaly (115 m/s = 416 km/h)
            "spdy": 42.5,
            "spdz": 0.0,
            "aclx": -28.5,  # Extreme deceleration
            "acly": 14.2,
            "aclz": 0.0,
            "hedx": 0.707,
            "hedy": 0.707,
            "hedz": 0.0,
            "posx_n": 4450.0,  # 250m noise offset
            "posy_n": 6320.0,
            "posz_n": 0.0,
            "spdx_n": 150.0,
            "spdy_n": 50.0,
            "spdz_n": 0.0,
            "aclx_n": -35.0,
            "acly_n": 20.0,
            "aclz_n": 0.0,
            "hedx_n": 0.5,
            "hedy_n": 0.866,
            "hedz_n": 0.0
        }
        res = await client.post("/api/model/predict", json=attack_bsm)
        assert res.status_code == 200, f"Attack prediction failed: {res.text}"
        attack_pred = res.json()
        print(f"✓ [TEST 5] POST /api/model/predict (Attack BSM)")
        print(f"           Vehicle:        {attack_pred['vehicle_id']}")
        print(f"           Predicted ID:   Class {attack_pred['predicted_class_id']}")
        print(f"           Attack Name:    {attack_pred['class_name']}")
        print(f"           Category:       {attack_pred['category']}")
        print(f"           Severity:       {attack_pred['severity']}")
        print(f"           Is Malicious:   {attack_pred['is_malicious']}")
        print(f"           Confidence:     {attack_pred['confidence_pct']}%")
        print(f"           Anomaly Score:  {attack_pred['anomaly_score']}")
        print(f"           Latency:        {attack_pred['inference_latency_ms']} ms")
        print(f"           Action:         {attack_pred['action']}")

        # 6. Test POST /api/model/predict/batch
        batch_payload = {
            "packets": [normal_bsm, attack_bsm, normal_bsm]
        }
        res = await client.post("/api/model/predict/batch", json=batch_payload)
        assert res.status_code == 200, f"Batch prediction failed: {res.text}"
        batch_res = res.json()
        assert batch_res["total_packets"] == 3
        print(f"✓ [TEST 6] POST /api/model/predict/batch (3 Packets)")
        print(f"           Total Packets:  {batch_res['total_packets']}")
        print(f"           Normal Count:   {batch_res['normal_packets']}")
        print(f"           Malicious Count:{batch_res['malicious_packets']}")
        print(f"           Total Latency:  {batch_res['total_latency_ms']} ms")
        print(f"           Avg Latency:    {batch_res['avg_latency_per_sample_ms']} ms/sample")
        print(f"           Throughput:     {batch_res['throughput_samples_per_second']} samples/sec")

    print("=" * 80)
    print("      ALL PHASE 3 API ENDPOINTS VALIDATED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(main())
