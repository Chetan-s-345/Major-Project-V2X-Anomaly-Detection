import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.model_service import model_service

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
df = pd.read_csv(DATASET_PATH, nrows=20_000)
df = df.sort_values(["senderPseudo", "sendTime", "messageID"]).reset_index(drop=True)
c0 = df[df["class"] == 0]
vc = c0["senderPseudo"].value_counts()
sp = vc[vc >= 5].index[0]
traj0 = c0[c0["senderPseudo"] == sp].head(5).to_dict(orient="records")
print("Real Class 0 trajectory packets (1st 2):")
for k, v in traj0[1].items():
    print(f"  {k}: {v}")

res = model_service.predict_batch(traj0, model_type="lightgbm")
print("LGB Batch on real Class 0:", [(p["predicted_class_id"], p["confidence_pct"]) for p in res["predictions"]])
res_rf = model_service.predict_batch(traj0, model_type="random_forest")
print("RF  Batch on real Class 0:", [(p["predicted_class_id"], p["confidence_pct"]) for p in res_rf["predictions"]])

# Test normal cruising BSM at ~70 km/h (19.4 m/s) with realistic VeReMi GNSS deltas
cruise_bsm = {
    "vehicle_id": "0xCRUISE-TEST",
    "type": 4.0,
    "posx": 550.0, "posy": 550.0, "posz": 0.0,
    "posx_n": 3.48, "posy_n": 3.47, "posz_n": 0.0,
    "spdx": 19.4, "spdy": 0.2, "spdz": 0.0,
    "spdx_n": 0.004, "spdy_n": 0.004, "spdz_n": 0.0,
    "aclx": 0.2, "acly": 0.0, "aclz": 0.0,
    "aclx_n": 0.0005, "acly_n": 0.0005, "aclz_n": 0.0,
    "hedx": 0.9999, "hedy": 0.01, "hedz": 0.0,
    "hedx_n": 20.0, "hedy_n": 17.5, "hedz_n": 0.0,
    "dt": 1.0, "dx": 19.4, "dy": 0.2, "dvx": 0.2, "dvy": 0.0,
    "use_history": False
}
print("Cruising Normal (LGB):", model_service.predict_single(cruise_bsm, "lightgbm"))
print("Cruising Normal (RF): ", model_service.predict_single(cruise_bsm, "random_forest"))
