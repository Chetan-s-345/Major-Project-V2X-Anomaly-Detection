import os
import sys
import time
import json
import numpy as np
import pandas as pd

DATASET_PATH = r"C:\Users\ugcet\Downloads\VeReMi_Extension Dataset for Misbehaviors in VANETs\VeReMi_Extension Dataset for Misbehaviors in VANETs\mixalldata_clean.tar.ZIP\mixalldata_clean\mixalldata_clean.csv"
WORKSPACE_DIR = r"C:\Users\ugcet\V2X-SENTINEL"
EVAL_RESULTS_PATH = os.path.join(WORKSPACE_DIR, "backend", "models", "evaluation_results.json")

def run_audit():
    print("=" * 80)
    print("      V2X SENTINEL AI - PHASE 1 & 2 DATASET AUDIT & MODEL DIAGNOSTIC")
    print("=" * 80)

    # 1. Inspect CSV File
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        return

    file_size_bytes = os.path.getsize(DATASET_PATH)
    file_size_gb = file_size_bytes / (1024 ** 3)
    file_size_mb = file_size_bytes / (1024 ** 2)
    print(f"\n[AUDIT 1] Dataset File Verification:")
    print(f"  Path: {DATASET_PATH}")
    print(f"  Size: {file_size_bytes:,} bytes ({file_size_mb:.2f} MB / {file_size_gb:.3f} GB)")

    # Read first 10k rows to inspect columns and dtypes
    df_sample = pd.read_csv(DATASET_PATH, nrows=10000)
    columns = list(df_sample.columns)
    print(f"\n[AUDIT 2] Exact Columns ({len(columns)} columns):")
    for i, col in enumerate(columns):
        print(f"  {i+1:2d}. {col:15s} (dtype: {str(df_sample[col].dtype)})")

    # 2. Chunked Inspection of All 3.19M Records
    print(f"\n[AUDIT 3] Full Dataset Chunked Scan (Missing values, Class distribution, Duplicates)...")
    start_time = time.time()
    chunk_size = 250_000
    total_records = 0
    null_counts = {col: 0 for col in columns}
    class_counts = {}
    sample_for_stats = []

    for chunk_idx, chunk in enumerate(pd.read_csv(DATASET_PATH, chunksize=chunk_size, low_memory=True)):
        n_rows = len(chunk)
        total_records += n_rows
        for col in columns:
            null_counts[col] += int(chunk[col].isnull().sum())
        
        # Class distribution
        vc = chunk['class'].value_counts()
        for k, v in vc.items():
            class_counts[int(k)] = class_counts.get(int(k), 0) + int(v)
            
        # Collect 5k from each chunk for deep statistical & correlation inspection
        sample_for_stats.append(chunk.sample(n=min(5000, n_rows), random_state=42 + chunk_idx))
        print(f"  Chunk {chunk_idx+1:2d}: Ingested {total_records:,} rows ({time.time() - start_time:.1f}s)")

    print(f"\n✓ Total Records Ingested: {total_records:,} rows in {time.time() - start_time:.2f}s")

    # Missing values
    total_nulls = sum(null_counts.values())
    print(f"\n[AUDIT 4] Missing Values Audit:")
    print(f"  Total Null/NaN fields: {total_nulls}")
    if total_nulls > 0:
        for col, cnt in null_counts.items():
            if cnt > 0:
                print(f"    - {col}: {cnt:,} nulls")
    else:
        print("  ✓ Zero missing values across all 30 columns.")

    # Class distribution
    print(f"\n[AUDIT 5] Class Distribution Across All 20 Classes:")
    normal_count = class_counts.get(0, 0)
    attack_count = total_records - normal_count
    print(f"  Class 0 (Normal BSM): {normal_count:,} ({normal_count / total_records * 100:.2f}%)")
    print(f"  Classes 1-19 (Attacks): {attack_count:,} ({attack_count / total_records * 100:.2f}%)")
    for c in sorted(class_counts.keys()):
        cnt = class_counts[c]
        print(f"    Class {c:2d}: {cnt:8,d} ({cnt / total_records * 100:5.2f}%)")

    # Combine statistical sample
    df_pooled = pd.concat(sample_for_stats, ignore_index=True)
    print(f"\nPooled statistical sample: {len(df_pooled):,} rows")

    # 3. Analyze Feature Differences Across Classes
    print(f"\n[AUDIT 6] Feature Analysis & Attack Separation Patterns:")
    # Compute magnitudes
    df_pooled['speed_mag'] = np.sqrt(df_pooled['spdx']**2 + df_pooled['spdy']**2 + df_pooled['spdz']**2)
    df_pooled['accel_mag'] = np.sqrt(df_pooled['aclx']**2 + df_pooled['acly']**2 + df_pooled['aclz']**2)
    df_pooled['pos_noise_mag'] = np.sqrt(df_pooled['posx_n']**2 + df_pooled['posy_n']**2 + df_pooled['posz_n']**2)
    df_pooled['spd_noise_mag'] = np.sqrt(df_pooled['spdx_n']**2 + df_pooled['spdy_n']**2 + df_pooled['spdz_n']**2)
    df_pooled['acl_noise_mag'] = np.sqrt(df_pooled['aclx_n']**2 + df_pooled['acly_n']**2 + df_pooled['aclz_n']**2)
    df_pooled['hed_noise_mag'] = np.sqrt(df_pooled['hedx_n']**2 + df_pooled['hedy_n']**2 + df_pooled['hedz_n']**2)

    # Check dot product of heading and speed (cosine similarity)
    spd_norm = np.maximum(df_pooled['speed_mag'], 1e-4)
    hed_norm = np.maximum(np.sqrt(df_pooled['hedx']**2 + df_pooled['hedy']**2), 1e-4)
    df_pooled['hed_spd_cos'] = (df_pooled['spdx']*df_pooled['hedx'] + df_pooled['spdy']*df_pooled['hedy']) / (spd_norm * hed_norm)

    print("\nMean speed_mag per class:")
    for c in sorted(df_pooled['class'].unique()):
        sub = df_pooled[df_pooled['class'] == c]
        print(f"  Class {c:2d}: speed_mag={sub['speed_mag'].mean():.2f} m/s, accel_mag={sub['accel_mag'].mean():.2f} m/s², hed_spd_cos={sub['hed_spd_cos'].mean():.3f}, pos_noise_mag={sub['pos_noise_mag'].mean():.2f}m")

    # 4. Review Existing Model Evaluation
    if os.path.exists(EVAL_RESULTS_PATH):
        with open(EVAL_RESULTS_PATH, 'r') as f:
            eval_data = json.load(f)
        print(f"\n[AUDIT 7] Baseline Model Diagnostic:")
        print(f"  Overall Accuracy:    {eval_data['metrics']['accuracy']}%")
        print(f"  Weighted F1:         {eval_data['metrics']['weighted_f1']}%")
        print(f"  Macro F1:            {eval_data['metrics']['macro_f1']}%")
        print(f"  Macro Precision:     {eval_data['metrics']['macro_precision']}%")
        print(f"  Macro Recall:        {eval_data['metrics']['macro_recall']}%")

        cm = np.array(eval_data['confusion_matrix'])
        row_0_total = cm[0].sum()
        row_0_correct = cm[0, 0]
        row_0_misclassified = row_0_total - row_0_correct
        print(f"\n  DIAGNOSIS ON CLASS 0 (NORMAL BSM):")
        print(f"    Total Actual Normal BSMs: {row_0_total:,}")
        print(f"    Correctly Predicted Normal: {row_0_correct:,} ({row_0_correct/row_0_total*100:.2f}%)")
        print(f"    Misclassified as Attacks:   {row_0_misclassified:,} ({row_0_misclassified/row_0_total*100:.2f}%)")
        
        top_confusions = []
        for c in range(1, 20):
            if cm[0, c] > 0:
                top_confusions.append((c, cm[0, c]))
        top_confusions.sort(key=lambda x: x[1], reverse=True)
        print(f"    Top Attack Classes Normal Was Misclassified As:")
        for c, cnt in top_confusions[:8]:
            print(f"      - Class {c:2d} ({eval_data['per_class_performance'][c]['class_name']}): {cnt:,} normal packets ({cnt/row_0_total*100:.2f}%)")

if __name__ == "__main__":
    run_audit()
