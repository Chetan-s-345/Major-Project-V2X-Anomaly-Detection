import time
import pandas as pd

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"

t0 = time.time()
counts_mod5 = {}
total_selected = 0
for chunk in pd.read_csv(DATASET_PATH, usecols=["sender", "class"], chunksize=400_000):
    sub = chunk[(chunk["sender"].astype("int64") % 5) == 0]
    total_selected += len(sub)
    vc = sub["class"].value_counts()
    for c, n in vc.items():
        counts_mod5[int(c)] = counts_mod5.get(int(c), 0) + int(n)

print(f"Full 3.19M scan in {time.time()-t0:.2f}s | Selected (sender % 5 == 0): {total_selected:,} rows")
for c in range(20):
    print(f"  Class {c:2d}: {counts_mod5.get(c, 0):,}")
