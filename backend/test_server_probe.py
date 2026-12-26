import sys
import time
import json
import urllib.request
import urllib.error
import threading
from pathlib import Path
import uvicorn

backend_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(backend_dir))

from app.main import app

def run_server():
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")

def probe_endpoints():
    print("Waiting 5s for FastAPI server to initialize model into memory...", flush=True)
    time.sleep(5)

    base_url = "http://127.0.0.1:8000"

    # 1. Health
    with urllib.request.urlopen(f"{base_url}/api/health") as resp:
        data = json.loads(resp.read().decode())
        print(f"✓ PROBE 1: GET /api/health -> Status: {data.get('status')}", flush=True)

    # 2. Model Status
    with urllib.request.urlopen(f"{base_url}/api/model/status") as resp:
        data = json.loads(resp.read().decode())
        print(f"✓ PROBE 2: GET /api/model/status -> Model: {data.get('model_name')}, Trees: {data.get('n_estimators')}, Classes: {data.get('trained_classes_count')}", flush=True)

    # 3. Model Metrics
    with urllib.request.urlopen(f"{base_url}/api/model/metrics") as resp:
        data = json.loads(resp.read().decode())
        print(f"✓ PROBE 3: GET /api/model/metrics -> Accuracy: {data.get('metrics', {}).get('accuracy')}%, Macro-F1: {data.get('metrics', {}).get('macro_f1')}%, Confusion Matrix Shape: {len(data.get('confusion_matrix', []))}x{len(data.get('confusion_matrix', [[]])[0])}", flush=True)

    # 4. Predict Normal BSM
    normal_req = urllib.request.Request(
        f"{base_url}/api/model/predict",
        data=json.dumps({
            "vehicle_id": "0xVEH-NORMAL-01",
            "type": 4.0,
            "posx": 258.74, "posy": 133.91, "posz": 0.0,
            "posx_n": 3.43, "posy_n": 3.47, "posz_n": 0.0,
            "spdx": -2.29, "spdy": 14.34, "spdz": 0.0,
            "aclx": 0.117, "acly": -0.733, "aclz": 0.0,
            "hedx": -0.141, "hedy": 0.990, "hedz": 0.0
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(normal_req) as resp:
        data = json.loads(resp.read().decode())
        print(f"✓ PROBE 4: POST /api/model/predict (Normal BSM) -> Class {data['predicted_class_id']}: {data['class_name']} (Is Malicious: {data['is_malicious']}, Latency: {data['inference_latency_ms']}ms)", flush=True)

    # 5. Predict Attack BSM
    attack_req = urllib.request.Request(
        f"{base_url}/api/model/predict",
        data=json.dumps({
            "vehicle_id": "0xROGUE-ATTACK-06",
            "type": 4.0,
            "posx": 258.74, "posy": 133.91, "posz": 0.0,
            "spdx": 85.5, "spdy": 45.2, "spdz": 0.0,  # Rogue velocity
            "aclx": -18.4, "acly": 12.1, "aclz": 0.0,
            "hedx": -0.141, "hedy": 0.990, "hedz": 0.0
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(attack_req) as resp:
        data = json.loads(resp.read().decode())
        print(f"✓ PROBE 5: POST /api/model/predict (Attack BSM) -> Class {data['predicted_class_id']}: {data['class_name']} (Is Malicious: {data['is_malicious']}, Action: {data['action']})", flush=True)

    print("\nALL HTTP ENDPOINT PROBES RETURNED 200 OK VIA NETWORK SOCKET!", flush=True)

if __name__ == "__main__":
    t = threading.Thread(target=run_server, daemon=True)
    t.start()
    probe_endpoints()
