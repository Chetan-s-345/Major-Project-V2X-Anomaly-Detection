import time
import numpy as np
import pandas as pd

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"

print("=== Inspecting ML Libraries ===")
for lib in ["sklearn", "lightgbm", "xgboost", "catboost", "torch"]:
    try:
        mod = __import__(lib)
        print(f"  {lib}: {getattr(mod, '__version__', 'installed')}")
    except ImportError:
        print(f"  {lib}: NOT INSTALLED")

print("\n=== Inspecting Dataset Row Structure & Sender Trajectories ===")
t0 = time.time()
df_head = pd.read_csv(DATASET_PATH, nrows=50_000)
print(f"Loaded first 50k rows in {time.time()-t0:.2f}s")
print("Unique classes in first 50k:", sorted(df_head["class"].unique().tolist()))
print("Unique senders in first 50k:", df_head["sender"].nunique())
print("Unique senderPseudo in first 50k:", df_head["senderPseudo"].nunique())

# Check if rows per sender have multiple packets and monotonic sendTime
sender_counts = df_head.groupby("sender").size()
print(f"Packets per sender stats (first 50k): min={sender_counts.min()}, median={sender_counts.median()}, max={sender_counts.max()}")

# Check if a single sender always has one class or multiple classes
sender_class_nunique = df_head.groupby("sender")["class"].nunique()
print(f"Senders with >1 class in first 50k: {(sender_class_nunique > 1).sum()} / {len(sender_class_nunique)}")

# Sample up to 5000 rows per class across chunks for per-class kinematic profile
print("\n=== Sampling up to 2,000 rows per class across dataset for kinematic profiling ===")
samples = {c: [] for c in range(20)}
need = set(range(20))
for chunk in pd.read_csv(DATASET_PATH, chunksize=300_000, low_memory=True):
    for c in list(need):
        sub = chunk[chunk["class"] == c]
        if len(sub) > 0:
            take = min(len(sub), 2000 - sum(len(x) for x in samples[c]))
            if take > 0:
                samples[c].append(sub.iloc[:take])
            if sum(len(x) for x in samples[c]) >= 2000:
                need.discard(c)
    if not need:
        break

df_prof = pd.concat([pd.concat(samples[c]) for c in range(20) if samples[c]], ignore_index=True)
df_prof["speed_mag"] = np.sqrt(df_prof["spdx"]**2 + df_prof["spdy"]**2 + df_prof["spdz"]**2)
df_prof["accel_mag"] = np.sqrt(df_prof["aclx"]**2 + df_prof["acly"]**2 + df_prof["aclz"]**2)
df_prof["pos_noise"] = np.sqrt(df_prof["posx_n"]**2 + df_prof["posy_n"]**2)
df_prof["spd_noise"] = np.sqrt(df_prof["spdx_n"]**2 + df_prof["spdy_n"]**2)
df_prof["acl_noise"] = np.sqrt(df_prof["aclx_n"]**2 + df_prof["acly_n"]**2)
df_prof["hed_noise"] = np.sqrt(df_prof["hedx_n"]**2 + df_prof["hedy_n"]**2)

vnorm = np.maximum(df_prof["speed_mag"], 1e-6)
hnorm = np.maximum(np.sqrt(df_prof["hedx"]**2 + df_prof["hedy"]**2), 1e-6)
df_prof["hed_spd_cos"] = (df_prof["spdx"]*df_prof["hedx"] + df_prof["spdy"]*df_prof["hedy"]) / (vnorm * hnorm)

cols = ["type", "posx", "posy", "speed_mag", "accel_mag", "pos_noise", "spd_noise", "acl_noise", "hed_noise", "hed_spd_cos"]
summary = df_prof.groupby("class")[cols].mean()
print("\nMean feature values per class (0..19):")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)
print(summary.round(3))
