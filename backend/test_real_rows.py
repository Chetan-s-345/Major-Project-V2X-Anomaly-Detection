import sys
import os
import json
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.model_service import model_service

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"

# Load 10 real rows from dataset
df = pd.read_csv(DATASET_PATH, nrows=10)
for idx, row in df.iterrows():
    p = row.to_dict()
    res = model_service.predict_single(p)
    print(f"Row {idx:2d} (Actual {int(row['class'])}): Predicted {res['predicted_class_id']:2d} ({res['class_name'][:25]:25s}) | Conf: {res['confidence_pct']:5.1f}% | Malicious: {res['is_malicious']}")
