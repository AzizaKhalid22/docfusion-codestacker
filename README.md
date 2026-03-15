# DocFusion — Intelligent Document Processing Pipeline
## 2026 ML Rihal CodeStacker Challenge

---

## 🧠 Overview

DocFusion is an end-to-end intelligent document processing pipeline designed to:
- **Extract** structured fields (vendor, date, total) from scanned receipt images
- **Detect** anomalous or suspicious documents using statistical and ML-based methods
- **Visualize** findings through an interactive web dashboard

The system processes documents from three unified datasets (SROIE, Find-It-Again, CORD) and outputs structured predictions compatible with the DocFusion Autograder Harness.

---
## 👩‍💻 About This Submission

Built  by **Aziza Al Harthy**, a Geophysics student at 
Sultan Qaboos University with a background in signal processing, 
seismic data analysis, and scientific computing.

The approach intentionally draws on geophysical intuition:
- **IQR over Z-score** — same reasoning as robust seismic outlier detection
- **Two-layer detection** — analogous to primary + quality control passes in data processing  
- **Confidence-aware output** — mirrors uncertainty quantification in geophysical models
- **Honest limitation documentation** — standard practice in scientific reporting

This is not a CS submission trying to be geophysics. 
It is a geophysics submission doing ML engineering.

---

## 🏗️ Architecture
```
Receipt Image / JSONL
        ↓
  OCR Extraction (EasyOCR)
        ↓
  Field Parsing (regex + position)
        ↓
  Feature Engineering (6 features)
        ↓
  Anomaly Detection
  ├── Rule-based (missing fields, future dates)
  └── ML-based (Logistic Regression, IQR outliers)
        ↓
  Prediction Output (JSONL)
        ↓
  Streamlit Dashboard (UI)
```

---

## 📁 Project Structure
```
ML/
├── my_submission/
│   ├── solution.py          ← AutoGrader entry point
│   └── pipeline/
│       ├── extractor.py     ← OCR + field extraction
│       └── __init__.py
├── app.py                   ← Streamlit web UI
├── notebooks/
│   └── 01_eda.ipynb         ← Level 1 EDA
├── data/
│   ├── sroie/               ← SROIE dataset
│   ├── findit2/             ← Find-It-Again dataset
│   └── prepared/            ← Unified training data
│       ├── train_with_forgeries.jsonl
│       ├── train.jsonl
│       └── cord_genuine.jsonl
├── prepare_data.py          ← SROIE preparation script
├── prepare_finditagain.py   ← Find-It-Again preparation script
├── prepare_cord.py          ← CORD preparation script
├── requirements.txt
└── README.md
```

---

## 🗂️ Dataset Usage

| Dataset | Role | Records | Used For |
|---|---|---|---|
| SROIE | Baseline English receipts | 626 | Field extraction training, IQR stats |
| Find-It-Again | Forgery ground truth | 988 | Binary classification training |
| CORD | Diverse layouts | 971 | Genuine sample augmentation |

All three datasets are unified into a single training corpus of **1,979 records**.

---

## ⚙️ How It Works

### Level 1: EDA
Exploratory analysis of all three datasets revealing:
- 16.5% forged vs 83.5% genuine class imbalance
- Forgers target popular vendors (GARDENIA, SANYU, 99 SPEED MART)
- Receipt totals are heavily right-skewed → IQR preferred over Z-score
- Field completeness is equal between genuine and forged records

### Level 2: Field Extraction
Two-path extraction strategy:
1. **JSONL fields** — if pre-extracted fields exist, use them directly (fast)
2. **OCR fallback** — EasyOCR reads raw images with confidence filtering

OCR pipeline:
- All text lines sorted by vertical position
- Vendor: first non-numeric high-confidence line at top
- Date: regex matching across 7 common date formats
- Total: keyword search ("TOTAL", "GRAND TOTAL") + largest decimal number fallback

### Level 3A: Anomaly Detection
Two-layer detection system:

**Layer 1 — Hard rules (always applied):**
- Missing vendor or total → suspicious
- Date in the future → suspicious
- Unparseable total → suspicious

**Layer 2 — ML model (Logistic Regression):**
- Trained on 1,979 records (genuine + forged)
- `class_weight="balanced"` handles 83/17 class imbalance
- 6 features: field presence flags, date validity, total value, IQR outlier flag
- IQR bounds computed from SROIE genuine receipts only (currency-consistent)

### Level 3B: Web UI
Streamlit dashboard with:
- Receipt image upload
- Automatic OCR field extraction with per-field confidence scores
- Editable fields for manual correction
- Three-tier verdict: High Confidence / Low Confidence / Genuine
- Explainable reasons for suspicious flags
- Bounding box annotation on suspicious receipts

### Level 4: Autograder Interface
`DocFusionSolution` class implements:
- `train()` — loads data, computes IQR stats, trains Logistic Regression, saves artifacts
- `predict()` — loads artifacts, extracts features, writes JSONL predictions
- Smart data supplementation: if autograder provides <100 records, supplements with prepared data

---

## 🚀 How to Run


### Install dependencies
```bash
pip install -r requirements.txt
```

### Prepare datasets
```bash
python prepare_data.py          # SROIE
python prepare_finditagain.py   # Find-It-Again
python prepare_cord.py          # CORD
```

### Run the web UI
```bash
streamlit run app.py
```

### Run local validation
```bash
python check_submission.py --submission ./my_submission
```

---

## 📦 Dependencies
```
datasets==3.5.0
Pillow==11.1.0
streamlit==1.43.2
scikit-learn==1.8.0
matplotlib==3.10.1
easyocr>=1.7.0
joblib>=1.3.0
```

Python 3.13+ required.

---

## ⚠️ Known Limitations & Design Tradeoffs

### OCR Limitations
| Limitation | Impact | Future Work |
|---|---|---|
| Vendor accuracy ~60-70% | Vendor may be misidentified | Fine-tune on receipt-specific data |
| Stylized fonts at receipt top have low confidence | First line often misread | Preprocessing + contrast enhancement |
| Handwriting not separately detected | Handwritten annotations not flagged as tampering | Dedicated handwriting detection model |
| English OCR only | Arabic/multilingual receipts partially read | `easyocr.Reader(['en', 'ar'])` — omitted to preserve autograder speed |

### Anomaly Detection Limitations
| Limitation | Impact | Future Work |
|---|---|---|
| Visual tampering undetected | Copy-paste forgeries, font mismatches missed | Image forensics / Error Level Analysis (ELA) |
| No cross-currency normalization | IQR outlier unreliable across currencies (MYR vs IDR vs OMR) | Currency detection + normalization layer |
| Model trained on text features only | Find-It-Again forgeries are mostly visual — model cannot learn them | Vision-based feature extraction |
| Missing fields ambiguous | Cannot distinguish "field absent in receipt" from "OCR failed to read it" | Confidence-aware field validation |

### UI Limitations
| Limitation | Impact | Future Work |
|---|---|---|
| Bounding boxes show detected fields, not tampered regions | Does not pinpoint exact forgery location | Pixel-level forgery localization |
| Low confidence verdict on model-only flags | Model may flag genuine receipts without clear reason | Calibrated probability thresholds |
| No batch processing | One receipt at a time | Batch upload + CSV export |

### Data Limitations
| Limitation | Impact | Future Work |
|---|---|---|
| CORD has no vendor/date fields | CORD records contribute volume but not field-level training | Use LayoutLM to extract CORD fields |
| IQR computed from Malaysian Ringgit receipts only | Outlier detection unreliable for other currencies | Multi-currency IQR per currency type |
| Find-It-Again forgeries are visual not statistical | Our statistical features cannot distinguish them | Add image-based features |

---

## 🔍 What We Tried & Why

**Why not use Donut or LayoutLM for extraction?**
These models (~500MB+) would exceed memory and inference time constraints in the autograder. Logistic Regression with hand-crafted features is ~100x faster and ~500x smaller.

**Why not use a local LLM for anomaly summaries?**
Local LLMs (Mistral 7B, LLaMA) require 4GB+ RAM and significant inference time — incompatible with autograder performance requirements.

**Why IQR over Z-score?**
Receipt totals are heavily right-skewed (most under 200, outliers up to 7838). Z-score assumes normality and fails on skewed distributions. IQR is robust to skew and outliers.

**Why supplement training data?**
The autograder's dummy dataset (20 records) is insufficient for binary classification. Supplementing with 1,979 real records produces a model that generalizes beyond dummy data.

**Why `class_weight="balanced"` in Logistic Regression?**
The dataset has 83.5% genuine vs 16.5% forged records. Without balancing, the model learns to predict "genuine" for everything and achieves 83% accuracy while catching zero fraud. Balanced weighting penalizes missed forgeries 5x more than missed genuine receipts.

**Why show confidence levels instead of just a binary verdict?**
OCR on real-world receipts is imperfect. A binary genuine/suspicious verdict without confidence misleads human reviewers. Confidence levels empower reviewers to correct OCR errors and make informed decisions.

**Why Arabic OCR was considered but not included:**
For a production deployment in Oman or the Gulf region, Arabic support is essential. EasyOCR supports Arabic via `easyocr.Reader(['en', 'ar'])`. It was omitted here to preserve autograder inference speed, but enabling it is a one-line change documented below.

---
---

## 🌍 Deployment Notes

### Arabic Support
Arabic OCR can be enabled by modifying `extractor.py`:
```python
# Current
reader = easyocr.Reader(['en'], gpu=False)

# For Arabic + English deployment (e.g. Oman)
reader = easyocr.Reader(['en', 'ar'], gpu=False)
```
This incurs a ~2x inference time cost and was omitted to optimize autograder performance.

### GPU Acceleration
EasyOCR is significantly faster with GPU:
```python
reader = easyocr.Reader(['en'], gpu=True)
```
### Docker
A `Dockerfile` and `.dockerignore` are included in the repository. 
The container exposes port 8501 for the Streamlit UI and includes 
all OCR and ML dependencies.

To build and run (requires virtualization enabled):
```bash
docker build -t docfusion .
docker run -p 8501:8501 docfusion
```

Note: Docker Desktop requires hardware virtualization (Intel VT-x / AMD-V) 
to be enabled in BIOS settings.

*Built by Aziza Al Harthy — 2026 ML Rihal CodeStacker Challenge — DocFusion: Operation Intelligent Documents*