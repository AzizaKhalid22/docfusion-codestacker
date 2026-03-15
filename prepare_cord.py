"""
Extracts total field from CORD and adds as genuine training records.
"""
import json
import os
from datasets import load_dataset

OUT_DIR  = "./data/prepared"
OUT_FILE = os.path.join(OUT_DIR, "cord_genuine.jsonl")

os.makedirs(OUT_DIR, exist_ok=True)

print("[cord] Loading CORD dataset...")
cord = load_dataset("naver-clova-ix/cord-v2")

records = []
for split in ["train", "validation", "test"]:
    for i, sample in enumerate(cord[split]):
        try:
            gt = json.loads(sample["ground_truth"])
            total = gt["gt_parse"]["total"]["total_price"]
            # Clean total — remove commas
            total = total.replace(",", "")

            record = {
                "id": f"cord_{split}_{i}",
                "image_path": f"images/cord_{split}_{i}.jpg",
                "fields": {
                    "vendor": None,   # CORD has no vendor field
                    "date":   None,   # CORD has no date field
                    "total":  total,
                },
                "label": {
                    "is_forged":  0,
                    "fraud_type": "none"
                }
            }
            records.append(record)
        except:
            pass

with open(OUT_FILE, "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

print(f"[cord] Wrote {len(records)} CORD records to {OUT_FILE}")
print(f"[cord] Sample: {records[0]}")