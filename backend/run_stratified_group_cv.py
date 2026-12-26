import os, sys, time, json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.feature_engineering import engineer_features_df

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
RANDOM_SEED = 42

chunks = []
for chunk in pd.read_csv(DATASET_PATH, chunksize=350_000, low_memory=True):
    hashed = ((chunk["sender"].astype(np.uint64) * np.uint64(2654435761)) >> np.uint64(16)) % np.uint64(1000)
    sub = chunk[hashed < 160]
    if len(sub) > 0:
        chunks.append(sub)
df = pd.concat(chunks, ignore_index=True)

X_df = engineer_features_df(df)
y = X_df.attrs["y"]
groups = X_df.attrs["sender"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
dev_idx, test_idx = next(gss.split(X_df, y, groups=groups))
X_dev, y_dev, g_dev = X_df.values[dev_idx], y[dev_idx], groups[dev_idx]

print("Running 3-Fold StratifiedGroupKFold CV on Development Set (20 classes stratified, 0 sender overlap)...")
sgkf = StratifiedGroupKFold(n_splits=3)
accs, wf1s, mf1s = [], [], []
for fold, (f_tr, f_va) in enumerate(sgkf.split(X_dev, y_dev, groups=g_dev), start=1):
    assert len(set(g_dev[f_tr]) & set(g_dev[f_va])) == 0
    assert len(np.unique(y_dev[f_tr])) == 20 and len(np.unique(y_dev[f_va])) == 20
    sc = StandardScaler()
    Xf_tr = sc.fit_transform(X_dev[f_tr])
    Xf_va = sc.transform(X_dev[f_va])
    clf = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.08, num_leaves=95,
        subsample=0.85, colsample_bytree=0.85, objective="multiclass",
        num_class=20, random_state=RANDOM_SEED, n_jobs=-1, verbose=-1
    )
    clf.fit(Xf_tr, y_dev[f_tr])
    preds = clf.predict(Xf_va)
    a = accuracy_score(y_dev[f_va], preds) * 100.0
    wf = f1_score(y_dev[f_va], preds, average="weighted", zero_division=0) * 100.0
    mf = f1_score(y_dev[f_va], preds, average="macro", zero_division=0) * 100.0
    accs.append(round(a, 2)); wf1s.append(round(wf, 2)); mf1s.append(round(mf, 2))
    print(f"  Fold {fold}/3 -> Acc: {a:.2f}% | Weighted F1: {wf:.2f}% | Macro F1: {mf:.2f}% (20/20 classes, 0 overlap)")

eval_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "evaluation_results.json")
with open(eval_path, "r") as f:
    ev = json.load(f)

ev["cv_results"] = {
    "folds": 3,
    "strategy": "StratifiedGroupKFold (sender, 0 overlap, 20 classes per fold)",
    "fold_accuracies": accs,
    "mean_cv_accuracy": round(float(np.mean(accs)), 2),
    "std_cv_accuracy": round(float(np.std(accs)), 2),
    "mean_cv_weighted_f1": round(float(np.mean(wf1s)), 2),
    "mean_cv_macro_f1": round(float(np.mean(mf1s)), 2),
}
with open(eval_path, "w") as f:
    json.dump(ev, f, indent=2)
print("Updated cv_results in evaluation_results.json:", ev["cv_results"])
