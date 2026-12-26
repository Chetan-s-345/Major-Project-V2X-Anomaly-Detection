import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.model_service import model_service

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"

# Scan chunks until we find at least one of each attack class
print("Scanning dataset chunks for sample attack packets...")
found_classes = {}
for chunk in pd.read_csv(DATASET_PATH, chunksize=100_000, low_memory=True):
    for c in range(20):
        if c not in found_classes:
            subset = chunk[chunk["class"] == c]
            if len(subset) > 0:
                found_classes[c] = subset.iloc[0].to_dict()
    if len(found_classes) >= 15:
        break

print(f"\nEvaluating Model Predictions across {len(found_classes)} real classes:")
print(f"{'Class':5s} | {'Actual Name':32s} | {'Pred ID':7s} | {'Pred Name':32s} | {'Conf':6s} | {'Result':7s}")
print("-" * 100)

correct = 0
for c in sorted(found_classes.keys()):
    row = found_classes[c]
    actual_name = model_service.class_mapping.get(c, f"Class {c}")
    res = model_service.predict_single(row)
    pred_id = res["predicted_class_id"]
    pred_name = res["class_name"]
    conf = res["confidence_pct"]
    is_match = (pred_id == c)
    if is_match:
        correct += 1
    status_str = "MATCH" if is_match else f"(Att={res['is_malicious']})"
    print(f"{c:5d} | {actual_name[:32]:32s} | {pred_id:7d} | {pred_name[:32]:32s} | {conf:5.1f}% | {status_str}")

print("-" * 100)
print(f"Exact Multi-Class Match: {correct}/{len(found_classes)} ({correct/len(found_classes)*100:.1f}%)")
