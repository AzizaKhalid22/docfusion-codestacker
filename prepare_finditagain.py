"""
Converts Find-It-Again dataset into our JSONL format.
Labels come from train.txt (column 4: forged 1/0)
Fields come from SROIE entities (same receipt IDs overlap)
"""
import json
import os
import csv

FINDIT_DIR  = "./data/findit2"
SROIE_DIR   = "./data/sroie/SROIE2019/train/entities"
OUT_DIR     = "./data/prepared"
OUT_FILE    = os.path.join(OUT_DIR, "train_with_forgeries.jsonl")

os.makedirs(OUT_DIR, exist_ok=True)

# Step 1: load SROIE entities into a lookup dictionary
# key = receipt ID, value = {vendor, date, total}
sroie_lookup = {}
for fname in os.listdir(SROIE_DIR):
    if not fname.endswith(".txt"):
        continue
    receipt_id = fname.replace(".txt", "")
    with open(os.path.join(SROIE_DIR, fname), encoding="utf-8") as f:
        try:
            entity = json.load(f)
            sroie_lookup[receipt_id] = {
                "vendor": entity.get("company", None),
                "date":   entity.get("date", None),
                "total":  entity.get("total", None),
            }
        except:
            pass

print(f"[prep] Loaded {len(sroie_lookup)} SROIE entities")

# Step 2: read Find-It-Again labels
records = []
for split in ["train", "val", "test"]:
    label_file = os.path.join(FINDIT_DIR, f"{split}.txt")
    img_dir    = os.path.join(FINDIT_DIR, split)

    with open(label_file, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # skip header

        for row in reader:
            if len(row) < 4:
                continue

            image_file = row[0].strip()          # e.g. X00016469622.png
            is_forged  = int(row[3].strip())     # 0 or 1

            receipt_id = image_file.replace(".png", "")

            # Get fields from SROIE if available
            fields = sroie_lookup.get(receipt_id, {
                "vendor": None,
                "date":   None,
                "total":  None,
            })

            record = {
                "id":         receipt_id,
                "image_path": f"images/{image_file}",
                "fields":     fields,
                "label": {
                    "is_forged":  is_forged,
                    "fraud_type": "forged" if is_forged else "none"
                }
            }
            records.append(record)

# Step 3: write JSONL
with open(OUT_FILE, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")

# Summary
forged  = sum(1 for r in records if r["label"]["is_forged"] == 1)
genuine = sum(1 for r in records if r["label"]["is_forged"] == 0)
matched = sum(1 for r in records if r["fields"]["vendor"] is not None)

print(f"[prep] Total records:  {len(records)}")
print(f"[prep] Forged:         {forged}")
print(f"[prep] Genuine:        {genuine}")
print(f"[prep] Matched SROIE:  {matched}")
print(f"[prep] Output:         {OUT_FILE}")