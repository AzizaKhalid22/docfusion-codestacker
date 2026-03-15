"""
Converts SROIE dataset into our JSONL format.
"""
import json
import os
from pathlib import Path

# Paths
SROIE_DIR = "./data/sroie/SROIE2019/train"
OUT_DIR   = "./data/prepared"
OUT_FILE  = os.path.join(OUT_DIR, "train.jsonl")

# Create output folder
os.makedirs(OUT_DIR, exist_ok=True)

entities_dir = os.path.join(SROIE_DIR, "entities")
records = []

for entity_file in sorted(os.listdir(entities_dir)):
    if not entity_file.endswith(".txt"):
        continue

    # Get the receipt ID (filename without extension)
    receipt_id = entity_file.replace(".txt", "")

    # Read the entity file
    entity_path = os.path.join(entities_dir, entity_file)
    with open(entity_path, encoding="utf-8") as f:
        try:
            entity = json.load(f)
        except:
            print(f"[skip] Could not parse {entity_file}")
            continue

    # Map SROIE fields to our format
    # Q1 answer: SROIE uses "company", we need "vendor"
    vendor = entity.get("company", None)
    date   = entity.get("date", None)
    total  = entity.get("total", None)

    record = {
        "id": receipt_id,
        "image_path": f"images/{receipt_id}.jpg",
        "fields": {
            "vendor": vendor,
            "date":   date,
            "total":  total,
        },
        "label": {
            "is_forged": 0,       # Q2 answer: all SROIE is genuine
            "fraud_type": "none"
        }
    }
    records.append(record)

# Write JSONL
with open(OUT_FILE, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

print(f"[done] Wrote {len(records)} records to {OUT_FILE}")

# Preview first 3
print("\n=== First 3 records ===")
for r in records[:3]:
    print(json.dumps(r, indent=2))

# Quick test: run training on real data
import sys
sys.path.insert(0, "./my_submission")
from solution import DocFusionSolution

sol = DocFusionSolution()
model_dir = sol.train("./data/prepared", "./tmp_work")
print(f"\n[test] Model saved to: {model_dir}")