import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
RANDOM_SEED = 42

t0 = time.time()
print("Reading 400,000 rows slice (contiguous simulation block with complete trajectories)...")
df = pd.read_csv(DATASET_PATH, nrows=400_000, low_memory=True)
print(f"Loaded {len(df):,} rows in {time.time()-t0:.2f}s. Classes present: {df['class'].nunique()}")
print("Class counts in 400k block:")
print(df["class"].value_counts().sort_index().to_dict())

# Sort strictly by senderPseudo and sendTime (simulate real-time RSU per-pseudonym RX queue)
t1 = time.time()
df = df.sort_values(["senderPseudo", "sendTime", "messageID"]).reset_index(drop=True)

eps = 1e-4
# Previous packet within same senderPseudo stream
grp = df.groupby("senderPseudo", sort=False)

dt = (df["sendTime"] - grp["sendTime"].shift(1)).fillna(1.0)
dt_safe = np.maximum(dt.values, eps)
has_prev = (~grp["sendTime"].shift(1).isna()).astype(float).values

dx = (df["posx"] - grp["posx"].shift(1)).fillna(0.0).values
dy = (df["posy"] - grp["posy"].shift(1)).fillna(0.0).values
dist_step = np.sqrt(dx**2 + dy**2)

dvx = (df["spdx"] - grp["spdx"].shift(1)).fillna(0.0).values
dvy = (df["spdy"] - grp["spdy"].shift(1)).fillna(0.0).values

# Implied velocity vs reported velocity
vx_imp = np.where(has_prev > 0, dx / dt_safe, df["spdx"].values)
vy_imp = np.where(has_prev > 0, dy / dt_safe, df["spdy"].values)
speed_imp = np.sqrt(vx_imp**2 + vy_imp**2)

# Kinematic consistency residuals! (Core physical laws)
pos_pred_err_x = np.where(has_prev > 0, dx - df["spdx"].values * dt.values, 0.0)
pos_pred_err_y = np.where(has_prev > 0, dy - df["spdy"].values * dt.values, 0.0)
pos_pred_err = np.sqrt(pos_pred_err_x**2 + pos_pred_err_y**2)

# Trapezoidal integration position check: dx - 0.5*(v_curr + v_prev)*dt
vprev_x = grp["spdx"].shift(1).fillna(df["spdx"]).values
vprev_y = grp["spdy"].shift(1).fillna(df["spdy"]).values
pos_trap_err = np.where(
    has_prev > 0,
    np.sqrt((dx - 0.5*(df["spdx"].values + vprev_x)*dt.values)**2 + (dy - 0.5*(df["spdy"].values + vprev_y)*dt.values)**2),
    0.0
)

spd_pred_err = np.where(
    has_prev > 0,
    np.sqrt((dvx - df["aclx"].values * dt.values)**2 + (dvy - df["acly"].values * dt.values)**2),
    0.0
)

# Duplicate position check (Constant pos / Replay)
is_same_pos = ((np.abs(dx) < 1e-5) & (np.abs(dy) < 1e-5) & (has_prev > 0)).astype(float)
is_same_spd = ((np.abs(dvx) < 1e-5) & (np.abs(dvy) < 1e-5) & (has_prev > 0)).astype(float)

# Rolling stats (window 3 & 5 over causal past)
speed_mag = np.sqrt(df["spdx"]**2 + df["spdy"]**2 + df["spdz"]**2)
accel_mag = np.sqrt(df["aclx"]**2 + df["acly"]**2 + df["aclz"]**2)
pos_noise_mag = np.sqrt(df["posx_n"]**2 + df["posy_n"]**2 + df["posz_n"]**2)
spd_noise_mag = np.sqrt(df["spdx_n"]**2 + df["spdy_n"]**2 + df["spdz_n"]**2)
acl_noise_mag = np.sqrt(df["aclx_n"]**2 + df["acly_n"]**2 + df["aclz_n"]**2)
hed_noise_mag = np.sqrt(df["hedx_n"]**2 + df["hedy_n"]**2 + df["hedz_n"]**2)

v_norm = np.maximum(speed_mag.values, 1e-6)
h_norm = np.maximum(np.sqrt(df["hedx"].values**2 + df["hedy"].values**2), 1e-6)
hed_spd_cos = (df["spdx"].values * df["hedx"].values + df["spdy"].values * df["hedy"].values) / (v_norm * h_norm)

# DT fraction (sub-second alignment check for Delayed / Replay / DoS)
dt_next = (grp["sendTime"].shift(-1) - df["sendTime"]).fillna(dt).values
sendTime_frac = np.mod(df["sendTime"].values, 1.0)
dt_var_local = np.abs(dt.values - dt_next)

# Rolling causal window features per senderPseudo
df["pos_pred_err"] = pos_pred_err
df["dt"] = dt.values
df["speed_mag"] = speed_mag.values
df["dist_step"] = dist_step

roll_err_mean = df.groupby("senderPseudo", sort=False)["pos_pred_err"].transform(lambda s: s.rolling(5, min_periods=1).mean()).values
roll_err_max = df.groupby("senderPseudo", sort=False)["pos_pred_err"].transform(lambda s: s.rolling(5, min_periods=1).max()).values
roll_dt_mean = df.groupby("senderPseudo", sort=False)["dt"].transform(lambda s: s.rolling(5, min_periods=1).mean()).values
roll_dt_min = df.groupby("senderPseudo", sort=False)["dt"].transform(lambda s: s.rolling(5, min_periods=1).min()).values
roll_spd_std = df.groupby("senderPseudo", sort=False)["speed_mag"].transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0)).values
roll_step_std = df.groupby("senderPseudo", sort=False)["dist_step"].transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0)).values

# Construct leakage-free feature matrix (NO sender, senderPseudo, messageID, or raw sendTime!)
X_df = pd.DataFrame({
    "type": df["type"].values,
    "posx": df["posx"].values, "posy": df["posy"].values, "posz": df["posz"].values,
    "posx_n": df["posx_n"].values, "posy_n": df["posy_n"].values, "posz_n": df["posz_n"].values,
    "spdx": df["spdx"].values, "spdy": df["spdy"].values, "spdz": df["spdz"].values,
    "spdx_n": df["spdx_n"].values, "spdy_n": df["spdy_n"].values, "spdz_n": df["spdz_n"].values,
    "aclx": df["aclx"].values, "acly": df["acly"].values, "aclz": df["aclz"].values,
    "aclx_n": df["aclx_n"].values, "acly_n": df["acly_n"].values, "aclz_n": df["aclz_n"].values,
    "hedx": df["hedx"].values, "hedy": df["hedy"].values, "hedz": df["hedz"].values,
    "hedx_n": df["hedx_n"].values, "hedy_n": df["hedy_n"].values, "hedz_n": df["hedz_n"].values,
    "speed_mag": speed_mag.values, "accel_mag": accel_mag.values,
    "pos_noise_mag": pos_noise_mag.values, "spd_noise_mag": spd_noise_mag.values,
    "acl_noise_mag": acl_noise_mag.values, "hed_noise_mag": hed_noise_mag.values,
    "hed_spd_cos": hed_spd_cos,
    "dt": dt.values, "has_prev": has_prev,
    "dx": dx, "dy": dy, "dist_step": dist_step,
    "dvx": dvx, "dvy": dvy,
    "speed_imp": speed_imp,
    "pos_pred_err": pos_pred_err, "pos_trap_err": pos_trap_err, "spd_pred_err": spd_pred_err,
    "speed_mismatch": np.abs(speed_imp - speed_mag.values),
    "is_same_pos": is_same_pos, "is_same_spd": is_same_spd,
    "roll_err_mean": roll_err_mean, "roll_err_max": roll_err_max,
    "roll_dt_mean": roll_dt_mean, "roll_dt_min": roll_dt_min,
    "roll_spd_std": roll_spd_std, "roll_step_std": roll_step_std,
})
y = df["class"].values
groups = df["sender"].values

print(f"Engineered {X_df.shape[1]} causal kinematic-trajectory features in {time.time()-t1:.2f}s.")

# STRICT GroupShuffleSplit by sender so unseen vehicles are tested (ZERO sender leakage!)
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
train_idx, test_idx = next(gss.split(X_df, y, groups=groups))

# Verify disjoint senders
train_senders = set(groups[train_idx])
test_senders = set(groups[test_idx])
assert len(train_senders & test_senders) == 0, "Sender leakage!"
print(f"Strict GroupSplit: Train={len(train_idx):,} ({len(train_senders)} senders) | Test={len(test_idx):,} ({len(test_senders)} unseen senders)")
print("Test classes:", len(np.unique(y[test_idx])))

X_train, X_test = X_df.values[train_idx], X_df.values[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("\nTraining LightGBM on GroupSplit trajectories...")
clf = lgb.LGBMClassifier(
    n_estimators=400, learning_rate=0.07, num_leaves=127,
    subsample=0.85, colsample_bytree=0.85, random_state=RANDOM_SEED,
    n_jobs=-1, verbose=-1
)
t2 = time.time()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(f"LightGBM Fit: {time.time()-t2:.2f}s")
print(f"  Accuracy:    {accuracy_score(y_test, y_pred)*100:.2f}%")
print(f"  Weighted F1: {f1_score(y_test, y_pred, average='weighted', zero_division=0)*100:.2f}%")
print(f"  Macro F1:    {f1_score(y_test, y_pred, average='macro', zero_division=0)*100:.2f}%")

print("\nTraining RandomForest on GroupSplit trajectories...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=28, class_weight="balanced_subsample",
    random_state=RANDOM_SEED, n_jobs=-1
)
t3 = time.time()
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print(f"RF Fit: {time.time()-t3:.2f}s")
print(f"  Accuracy:    {accuracy_score(y_test, y_pred_rf)*100:.2f}%")
print(f"  Weighted F1: {f1_score(y_test, y_pred_rf, average='weighted', zero_division=0)*100:.2f}%")
print(f"  Macro F1:    {f1_score(y_test, y_pred_rf, average='macro', zero_division=0)*100:.2f}%")
