import json
import numpy as np

with open("backend/models/evaluation_results.json") as f:
    data = json.load(f)

cm = np.array(data["confusion_matrix"])
class_names = {p["class_id"]: p["class_name"] for p in data["per_class_performance"]}

print(f"{'Class':2s} | {'Actual Class Name':30s} | {'Total':5s} | Top 3 Predicted Destinations (Class: Count, %)")
print("-" * 95)

for c in range(20):
    row = cm[c]
    total = np.sum(row)
    # Sort destinations descending
    sorted_dests = np.argsort(row)[::-1]
    top3 = []
    for d in sorted_dests[:3]:
        pct = (row[d] / total * 100) if total > 0 else 0
        top3.append(f"C{d} ({class_names[d][:12]}): {row[d]} ({pct:.1f}%)")
    print(f"{c:2d} | {class_names[c][:30]:30s} | {total:5d} | {'; '.join(top3)}")
