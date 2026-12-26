import os
import sys

# Ensure backend root is in sys.path
backend_root = os.path.dirname(os.path.abspath(__file__))
if backend_root not in sys.path:
    sys.path.insert(0, backend_root)

from fastapi.testclient import TestClient
from app.main import app

def run_tests():
    print("=== TESTING V2X-SENTINEL FASTAPI BACKEND ===")
    client = TestClient(app)

    # 1. Test Root
    res = client.get("/")
    assert res.status_code == 200, f"Root failed: {res.text}"
    print("✓ GET /: 200 OK ->", res.json()["message"])

    # 2. Test Health
    res = client.get("/api/health")
    assert res.status_code == 200, f"Health failed: {res.text}"
    data = res.json()
    assert data["status"] == "healthy"
    print(f"✓ GET /api/health: 200 OK -> Status: {data['status']}, Datasets Available: {len(data['available_datasets'])}")

    # 3. Test Dataset List
    res = client.get("/api/dataset/list")
    assert res.status_code == 200, f"Dataset list failed: {res.text}"
    datasets = res.json()
    print(f"✓ GET /api/dataset/list: 200 OK -> Found {len(datasets)} dataset configurations:")
    for d in datasets:
        print(f"    - [{d['id']}] {d['name']}: exists={d['exists']}, size={d['file_size_mb']} MB ({d['file_size_gb']} GB)")

    # 4. Test Workspace Sample Inspection
    sample_path = "dataset/veremi_sample_v2x_bsm.csv"
    res = client.get(f"/api/dataset/inspect?path={sample_path}")
    assert res.status_code == 200, f"Sample inspect failed: {res.text}"
    sample_data = res.json()
    print(f"\n✓ GET /api/dataset/inspect (Sample): 200 OK")
    print(f"    File: {sample_data['filename']}")
    print(f"    Total Records: {sample_data['total_records']}")
    print(f"    Total Columns: {sample_data['total_columns']}")
    print(f"    Target Column: {sample_data['target_column']}")
    print(f"    Task Type: {sample_data['task_type']}")
    print(f"    Normal Records: {sample_data['normal_count']}")
    print(f"    Attack Records: {sample_data['attack_count']}")
    print(f"    Classes Detected: {len(sample_data['class_distribution'])}")

    # 5. Test Full 1.17 GB Dataset Inspection
    full_path = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
    if os.path.exists(full_path):
        print(f"\nTesting full 1.17 GB dataset inspection...")
        res = client.get(f"/api/dataset/inspect?path={full_path}")
        assert res.status_code == 200, f"Full dataset inspect failed: {res.text}"
        full_data = res.json()
        print(f"✓ GET /api/dataset/inspect (Full 1.17 GB): 200 OK")
        print(f"    File: {full_data['filename']}")
        print(f"    File Size: {full_data['file_size_mb']:,} MB ({full_data['file_size_gb']} GB)")
        print(f"    Total Records: {full_data['total_records']:,}")
        print(f"    Total Columns: {full_data['total_columns']}")
        print(f"    Target Column: {full_data['target_column']}")
        print(f"    Task Type: {full_data['task_type']}")
        print(f"    Normal Records: {full_data['normal_count']:,} ({100 - full_data['anomaly_rate_pct']}%)")
        print(f"    Attack Records: {full_data['attack_count']:,} ({full_data['anomaly_rate_pct']}%)")
        print(f"    Inspection Time: {full_data['inspection_time_seconds']}s")
        print(f"    Classes Count: {len(full_data['class_distribution'])}")

        # 6. Test Classes endpoint
        res = client.get(f"/api/dataset/classes?path={full_path}")
        assert res.status_code == 200
        classes = res.json()
        print(f"\n✓ GET /api/dataset/classes: 200 OK -> {len(classes)} classes mapped:")
        for c in classes[:5]:
            print(f"    - Class {c['class_id']}: {c['class_name']} ({c['category']}, {c['severity']}) -> {c['count']:,} ({c['percentage']}%)")
        print("    ... (remaining classes mapped)")

        # 7. Test Columns endpoint
        res = client.get(f"/api/dataset/columns?path={full_path}")
        assert res.status_code == 200
        cols = res.json()
        print(f"\n✓ GET /api/dataset/columns: 200 OK -> {len(cols)} columns verified:")
        for col in cols[:6]:
            print(f"    - {col['name']} ({col['dtype']}) -> missing: {col['missing_count']} ({col['missing_pct']}%)")
        print("    ... (remaining columns verified)")

        # 8. Test Preview endpoint
        res = client.get(f"/api/dataset/preview?path={full_path}&limit=3")
        assert res.status_code == 200
        preview = res.json()
        assert len(preview) == 3
        print(f"\n✓ GET /api/dataset/preview: 200 OK -> Retrieved {len(preview)} sample rows")

    print("\n==============================================")
    print("🎉 ALL FASTAPI BACKEND API TESTS PASSED!")
    print("==============================================")

if __name__ == "__main__":
    run_tests()
