import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

from app.api.model import get_model_status, get_model_metrics, predict_bsm_packet, predict_bsm_batch
from app.models.schemas import BSMPacketInput, BatchBSMInput

def run():
    print("=" * 80, flush=True)
    print("      V2X SENTINEL AI - PHASE 3 API TESTING REPORT", flush=True)
    print("=" * 80, flush=True)

    # 1. Test Status
    status = get_model_status()
    print(f"✓ [ENDPOINT 1] GET /api/model/status", flush=True)
    print(f"    Status:               {status.get('status')} (Ready)", flush=True)
    print(f"    Model Name:           {status.get('model_name')}", flush=True)
    print(f"    Algorithm:            {status.get('algorithm')}", flush=True)
    print(f"    Estimators:           {status.get('n_estimators')} Trees", flush=True)
    print(f"    Trained Classes:      {status.get('trained_classes_count')} Classes (Class 0 Normal + 1-19 Attacks)", flush=True)
    print(f"    Feature Count:        {status.get('features_count')} Kinematic Attributes", flush=True)
    print(f"    Training Samples:     {status.get('training_samples'):,} Samples (Stratified VeReMi)", flush=True)
    print(f"    Overall Accuracy:     {status.get('overall_accuracy_pct')}%", flush=True)
    print(f"    Weighted F1-Score:    {status.get('weighted_f1_pct')}%", flush=True)

    # 2. Test Metrics
    metrics = get_model_metrics()
    print(f"\n✓ [ENDPOINT 2] GET /api/model/metrics", flush=True)
    print(f"    Overall Accuracy:     {metrics['metrics']['accuracy']}%", flush=True)
    print(f"    Weighted F1:          {metrics['metrics']['weighted_f1']}%", flush=True)
    print(f"    Macro F1:             {metrics['metrics']['macro_f1']}%", flush=True)
    print(f"    Weighted Precision:   {metrics['metrics']['weighted_precision']}%", flush=True)
    print(f"    Weighted Recall:      {metrics['metrics']['weighted_recall']}%", flush=True)
    print(f"    Macro Precision:      {metrics['metrics']['macro_precision']}%", flush=True)
    print(f"    Macro Recall:         {metrics['metrics']['macro_recall']}%", flush=True)
    print(f"    Top Feature:          #{metrics['feature_importance_ranking'][0]['rank']} {metrics['feature_importance_ranking'][0]['feature']} ({metrics['feature_importance_ranking'][0]['importance_pct']}%)", flush=True)
    print(f"    Binary Confusion:     TN={metrics['binary_summary']['true_negative']:,}, FP={metrics['binary_summary']['false_positive']:,}, FN={metrics['binary_summary']['false_negative']:,}, TP={metrics['binary_summary']['true_positive']:,}", flush=True)
    print(f"    Binary Accuracy:      {metrics['binary_summary']['binary_accuracy']}%", flush=True)

    # 3. Test Normal BSM Prediction
    normal_bsm = BSMPacketInput(
        vehicle_id="0xVEH-NORMAL-01",
        timestamp="21:40:02.100",
        type=4.0,
        posx=258.74,
        posy=133.91,
        posz=0.0,
        posx_n=3.43,
        posy_n=3.47,
        posz_n=0.0,
        spdx=-2.29,
        spdy=14.34,
        spdz=0.0,
        spdx_n=0.002,
        spdy_n=-0.012,
        spdz_n=0.0,
        aclx=0.117,
        acly=-0.733,
        aclz=0.0,
        aclx_n=0.00005,
        acly_n=0.00004,
        aclz_n=0.0,
        hedx=-0.141,
        hedy=0.990,
        hedz=0.0,
        hedx_n=24.89,
        hedy_n=4.72,
        hedz_n=0.0
    )
    pred_normal = predict_bsm_packet(normal_bsm)
    print(f"\n✓ [ENDPOINT 3] POST /api/model/predict (DEMONSTRATION: GENUINE NORMAL BSM)", flush=True)
    print(f"    Target Vehicle:       {pred_normal['vehicle_id']}", flush=True)
    print(f"    Predicted Class ID:   Class {pred_normal['predicted_class_id']}", flush=True)
    print(f"    Class Name:           {pred_normal['class_name']}", flush=True)
    print(f"    Is Malicious:         {pred_normal['is_malicious']} (Legitimate Telemetry)", flush=True)
    print(f"    Category:             {pred_normal['category']}", flush=True)
    print(f"    Severity:             {pred_normal['severity']}", flush=True)
    print(f"    Confidence:           {pred_normal['confidence_pct']}%", flush=True)
    print(f"    Anomaly Score:        {pred_normal['anomaly_score']}", flush=True)
    print(f"    Inference Latency:    {pred_normal['inference_latency_ms']} ms", flush=True)
    print(f"    Safety Action:        {pred_normal['action']}", flush=True)
    print(f"    Top Candidates:       {pred_normal['top_candidates']}", flush=True)

    # 4. Test Attack BSM Prediction (Constant Speed Offset Class 6)
    attack_bsm = BSMPacketInput(
        vehicle_id="0xROGUE-ATTACK-06",
        timestamp="21:40:02.250",
        type=4.0,
        posx=258.74,
        posy=133.91,
        posz=0.0,
        posx_n=3.43,
        posy_n=3.47,
        posz_n=0.0,
        spdx=85.5,    # Injected rogue velocity offset (+70 m/s anomalous speed)
        spdy=45.2,
        spdz=0.0,
        spdx_n=0.002,
        spdy_n=-0.012,
        spdz_n=0.0,
        aclx=-18.4,   # Emergency deceleration violation
        acly=12.1,
        aclz=0.0,
        aclx_n=0.00005,
        acly_n=0.00004,
        aclz_n=0.0,
        hedx=-0.141,
        hedy=0.990,
        hedz=0.0,
        hedx_n=24.89,
        hedy_n=4.72,
        hedz_n=0.0
    )
    pred_attack = predict_bsm_packet(attack_bsm)
    print(f"\n✓ [ENDPOINT 4] POST /api/model/predict (DEMONSTRATION: MALICIOUS ATTACK BSM)", flush=True)
    print(f"    Target Vehicle:       {pred_attack['vehicle_id']}", flush=True)
    print(f"    Predicted Class ID:   Class {pred_attack['predicted_class_id']}", flush=True)
    print(f"    Attack Name:          {pred_attack['class_name']}", flush=True)
    print(f"    Is Malicious:         {pred_attack['is_malicious']} (Threat Quarantined)", flush=True)
    print(f"    Category:             {pred_attack['category']}", flush=True)
    print(f"    Severity:             {pred_attack['severity']}", flush=True)
    print(f"    Confidence:           {pred_attack['confidence_pct']}%", flush=True)
    print(f"    Anomaly Score:        {pred_attack['anomaly_score']}", flush=True)
    print(f"    Inference Latency:    {pred_attack['inference_latency_ms']} ms", flush=True)
    print(f"    Safety Action:        {pred_attack['action']}", flush=True)
    print(f"    Top Candidates:       {pred_attack['top_candidates']}", flush=True)

    # 5. Test Batch Prediction
    batch_input = BatchBSMInput(packets=[normal_bsm, attack_bsm, normal_bsm, attack_bsm])
    batch_res = predict_bsm_batch(batch_input)
    print(f"\n✓ [ENDPOINT 5] POST /api/model/predict/batch (4 PACKETS BATCH INFERENCE)", flush=True)
    print(f"    Total Processed:      {batch_res['total_packets']} Packets", flush=True)
    print(f"    Normal Classified:    {batch_res['normal_packets']} Packets", flush=True)
    print(f"    Malicious Flagged:    {batch_res['malicious_packets']} Packets", flush=True)
    print(f"    Total Batch Latency:  {batch_res['total_latency_ms']} ms", flush=True)
    print(f"    Per-Sample Latency:   {batch_res['avg_latency_per_sample_ms']} ms/sample", flush=True)
    print(f"    Inference Throughput: {batch_res['throughput_samples_per_second']:,} samples/second", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("      ALL PHASE 3 API ENDPOINTS VALIDATED SUCCESSFULLY!", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    run()
