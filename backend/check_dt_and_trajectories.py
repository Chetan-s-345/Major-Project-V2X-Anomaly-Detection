import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.model_service import model_service

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
df = pd.read_csv(DATASET_PATH, nrows=50_000)
df = df.sort_values(["senderPseudo", "sendTime", "messageID"]).reset_index(drop=True)
df["dt"] = df.groupby("senderPseudo")["sendTime"].diff()
print("Median dt per class in VeReMi:")
print(df.groupby("class")["dt"].median().round(3).to_dict())

print("\nTesting ModelService stateful prediction on real sequential trajectories from each class (using unseen tail):")
df_tail = pd.read_csv(DATASET_PATH, skiprows=range(1, 2_500_000), nrows=60_000)
df_tail = df_tail.sort_values(["senderPseudo", "sendTime", "messageID"]).reset_index(drop=True)

# Take one sender per class with >= 5 packets
tested = 0
correct_lgb = 0
correct_rf = 0
for c in range(20):
    sub_c = df_tail[df_tail["class"] == c]
    if len(sub_c) == 0:
        continue
    # pick a senderPseudo with at least 4 packets
    vc = sub_c["senderPseudo"].value_counts()
    sp = vc[vc >= 4].index[0] if len(vc[vc >= 4]) > 0 else sub_c["senderPseudo"].iloc[0]
    traj = sub_c[sub_c["senderPseudo"] == sp].to_dict(orient="records")
    # feed trajectory sequentially
    res_lgb = model_service.predict_batch(traj, model_type="lightgbm")
    res_rf = model_service.predict_batch(traj, model_type="random_forest")
    pred_l = res_lgb["predictions"][-1]["predicted_class_id"]
    pred_r = res_rf["predictions"][-1]["predicted_class_id"]
    tested += 1
    if pred_l == c: correct_lgb += 1
    if pred_r == c: correct_rf += 1
    print(f"  Class {c:2d}: True={c:2d} | LGB Pred={pred_l:2d} (Conf={res_lgb['predictions'][-1]['confidence_pct']:5.1f}%) | RF Pred={pred_r:2d} (Conf={res_rf['predictions'][-1]['confidence_pct']:5.1f}%)")

print(f"\nSequential Real Trajectory Check: LightGBM {correct_lgb}/{tested}, RandomForest {correct_rf}/{tested}")
