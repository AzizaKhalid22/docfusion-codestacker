"""
DocFusion Solution - My Submission
Pipeline: feature extraction + logistic regression + anomaly detection
"""

import json
import os
from datetime import datetime
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class DocFusionSolution:

    def train(self, train_dir: str, work_dir: str) -> str:
        model_dir = os.path.join(work_dir, "model")
        os.makedirs(model_dir, exist_ok=True)

        # Try forgeries file first, fall back to standard
        forgeries_path = os.path.join(train_dir, "train_with_forgeries.jsonl")
        standard_path  = os.path.join(train_dir, "train.jsonl")
        train_jsonl = forgeries_path if os.path.exists(forgeries_path) else standard_path
        print(f"[train] Using: {os.path.basename(train_jsonl)}")

        records = []
        with open(train_jsonl) as f:
            for line in f:
                records.append(json.loads(line))

        print(f"[train] Autograder provided {len(records)} records")

        # If small dataset → supplement with our prepared data
        if len(records) < 100:
            print("[train] Small dataset detected — supplementing with prepared data")
            prepared_paths = [
                os.path.join(os.path.dirname(__file__), "../data/prepared/train_with_forgeries.jsonl"),
                os.path.join(os.path.dirname(__file__), "../data/prepared/train.jsonl"),
            ]
            for path in prepared_paths:
                path = os.path.normpath(path)
                if os.path.exists(path):
                    with open(path) as f:
                        extra = [json.loads(line) for line in f]
                    records.extend(extra)
                    print(f"[train] Added {len(extra)} records from {path}")
                    break

            # Also load CORD genuine records
            cord_path = os.path.normpath(
                os.path.join(os.path.dirname(__file__), "../data/prepared/cord_genuine.jsonl")
            )
            if os.path.exists(cord_path):
                with open(cord_path) as f:
                    cord_records = [json.loads(line) for line in f]
                records.extend(cord_records)
                print(f"[train] Added {len(cord_records)} CORD records")

        print(f"[train] Total training records: {len(records)}")

        # Compute IQR stats from genuine SROIE receipts only (not CORD)
        totals = []
        for r in records:
            if r["label"]["is_forged"] == 0:
                if r["id"].startswith("cord_"):
                    continue
                try:
                    totals.append(float(r["fields"]["total"]))
                except:
                    pass

        totals_sorted = sorted(totals)
        n   = len(totals_sorted)
        q1  = totals_sorted[n // 4]
        q3  = totals_sorted[(3 * n) // 4]
        iqr = q3 - q1
        stats = {
            "lower": q1 - 1.5 * iqr,
            "upper": q3 + 1.5 * iqr,
        }

        # Extract features and labels
        X, y = [], []
        for r in records:
            features = self._extract_features(r["fields"], stats)
            label    = r["label"]["is_forged"]
            X.append(features)
            y.append(label)

        # Train logistic regression
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        )
        model.fit(X_scaled, y)

        # Save everything
        joblib.dump(model,  os.path.join(model_dir, "model.pkl"))
        joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
        with open(os.path.join(model_dir, "stats.json"), "w") as f:
            json.dump(stats, f)

        print(f"[train] Features per record: {len(X[0])}")
        return model_dir


    def predict(self, model_dir: str, data_dir: str, out_path: str) -> None:
        model  = joblib.load(os.path.join(model_dir, "model.pkl"))
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
        with open(os.path.join(model_dir, "stats.json")) as f:
            stats = json.load(f)

        test_jsonl = os.path.join(data_dir, "test.jsonl")
        with open(test_jsonl) as f:
            records = [json.loads(line) for line in f]

        with open(out_path, "w") as f:
            for r in records:
                fields    = r.get("fields", {})
                features  = self._extract_features(fields, stats)
                X_scaled  = scaler.transform([features])
                is_forged = int(model.predict(X_scaled)[0])

                prediction = {
                    "id":        r["id"],
                    "vendor":    fields.get("vendor", None),
                    "date":      fields.get("date", None),
                    "total":     fields.get("total", None),
                    "is_forged": is_forged,
                }
                f.write(json.dumps(prediction) + "\n")

        print(f"[predict] Wrote {len(records)} predictions to {out_path}")


    def _extract_features(self, fields, stats):
        vendor = fields.get("vendor", None)
        date   = fields.get("date", None)
        total  = fields.get("total", None)

        has_vendor = 1 if vendor is not None else 0
        has_date   = 1 if date   is not None else 0
        has_total  = 1 if total  is not None else 0

        date_is_future = 0
        if date:
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%y",
                        "%d-%m-%Y", "%d %b %Y", "%a %d %b %Y"):
                try:
                    receipt_date = datetime.strptime(date, fmt).date()
                    if receipt_date > datetime.today().date():
                        date_is_future = 1
                    break
                except:
                    continue

        total_value = 0.0
        if total:
            try:
                total_value = float(total)
            except:
                pass

        total_is_outlier = 0
        if total_value != 0.0:
            if total_value < stats["lower"] or total_value > stats["upper"]:
                total_is_outlier = 1

        return [
            has_vendor,
            has_date,
            has_total,
            date_is_future,
            total_value,
            total_is_outlier,
        ]