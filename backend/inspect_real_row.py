import pandas as pd
import json

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"

df = pd.read_csv(DATASET_PATH, nrows=5)
c0 = df.iloc[0].to_dict()
print("Class 0 actual row:")
for k, v in c0.items():
    print(f"  {k}: {v}")
