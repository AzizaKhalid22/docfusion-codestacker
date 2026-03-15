"""
DocFusion Web UI - Level 3B
Receipt upload + field extraction + anomaly detection
"""
import streamlit as st
import json
import sys
import os
import joblib
import tempfile
from PIL import Image, ImageDraw
from datetime import datetime

sys.path.insert(0, "./my_submission")
from solution import DocFusionSolution
from pipeline.extractor import extract_fields_from_image

st.set_page_config(page_title="DocFusion", page_icon="🔍", layout="wide")
st.title("🔍 DocFusion — Intelligent Document Inspector")
st.markdown("Upload a receipt to extract fields and detect anomalies.")

@st.cache_resource
def load_model():
    sol = DocFusionSolution()
    model_dir = sol.train("./data/prepared", "./tmp_work")
    with open(os.path.join(model_dir, "stats.json")) as f:
        stats = json.load(f)
    return sol, model_dir, stats

@st.cache_resource
def load_ocr():
    import easyocr
    return easyocr.Reader(['en'], gpu=False)

def draw_suspicious_boxes(image, bboxes):
    """Draw red boxes around detected fields on suspicious receipts."""
    img  = image.copy()
    draw = ImageDraw.Draw(img)
    for field_name, bbox in bboxes.items():
        if bbox is not None:
            pts = [(bbox[0][0], bbox[0][1]),
                   (bbox[2][0], bbox[2][1])]
            draw.rectangle(pts, outline="red", width=3)
    return img

ocr_reader = load_ocr()
sol, model_dir, stats = load_model()

# Initialize session state
if "prediction_made" not in st.session_state:
    st.session_state["prediction_made"] = False
if "annotated_image" not in st.session_state:
    st.session_state["annotated_image"] = None

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Receipt")
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)
        st.session_state["current_image"] = image
        st.image(image, caption="Uploaded Receipt", use_container_width=True)
    else:
        st.session_state["prediction_made"] = False
        st.session_state["annotated_image"] = None
        st.info("Upload a receipt image to begin analysis.")

with col2:
    st.subheader("📋 Extracted Fields")

    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        with st.spinner("🔍 Extracting fields from receipt..."):
            extracted = extract_fields_from_image(tmp_path, ocr_reader)
        os.unlink(tmp_path)

        st.success("✅ Fields extracted — review and correct if needed")

        vendor = st.text_input("Vendor", value=extracted["vendor"] or "", placeholder="e.g. ACME Corp")
        date   = st.text_input("Date",   value=extracted["date"]   or "", placeholder="e.g. 2024-01-24")
        total  = st.text_input("Total",  value=extracted["total"]  or "", placeholder="e.g. 141.14")

        # Confidence indicators
        conf = extracted.get("confidence", {})
        col_v, col_d, col_t = st.columns(3)

        def confidence_badge(label, score):
            if score >= 0.6:
                st.success(f"✅ {label}: {score:.0%}")
            elif score >= 0.3:
                st.warning(f"⚠️ {label}: {score:.0%}")
            else:
                st.error(f"❌ {label}: {score:.0%} — please verify")

        with col_v:
            confidence_badge("Vendor", conf.get("vendor", 0))
        with col_d:
            confidence_badge("Date", conf.get("date", 0))
        with col_t:
            confidence_badge("Total", conf.get("total", 0))

        low_conf = [k for k, v in conf.items() if v < 0.3 and v > 0]
        if low_conf:
            st.warning(f"⚠️ Low OCR confidence on: {', '.join(low_conf)}. Please review and correct.")

        if st.button("🔍 Analyse Receipt"):
            fields = {
                "vendor": vendor.strip() if vendor and vendor.strip() else None,
                "date":   date.strip()   if date   and date.strip()   else None,
                "total":  total.strip()  if total  and total.strip()  else None,
            }

            # Run model prediction
            features   = sol._extract_features(fields, stats)
            clf        = joblib.load(os.path.join(model_dir, "model.pkl"))
            scaler     = joblib.load(os.path.join(model_dir, "scaler.pkl"))
            prediction = int(clf.predict(scaler.transform([features]))[0])

            # Hard rule overrides + collect reasons
            reasons = []

            if fields["vendor"] is None:
                prediction = 1
                reasons.append("⚠️ Vendor name not detected — field may be absent or unclear in image")

            if fields["total"] is None:
                prediction = 1
                reasons.append("⚠️ Total amount not detected — field may be absent or unclear in image")

            if fields["date"] is None:
                reasons.append("⚠️ Transaction date not detected — field may be absent or unclear in image")
            else:
                for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%y",
                            "%d-%m-%Y", "%d %b %Y", "%b %d %Y", "%b %d, %Y", "%a %d %b %Y"):
                    try:
                        d = datetime.strptime(fields["date"], fmt).date()
                        if d > datetime.today().date():
                            prediction = 1
                            reasons.append(f"⚠️ Date {fields['date']} is in the future")
                        break
                    except:
                        continue

            # Save annotated image to session state
            if prediction == 1:
                current_image = st.session_state.get("current_image", image)
                annotated = draw_suspicious_boxes(current_image, extracted.get("bboxes", {}))
                st.session_state["annotated_image"] = annotated
            else:
                st.session_state["annotated_image"] = None

            st.session_state["prediction_made"] = True

            st.divider()

            if prediction == 1:
                if reasons:
                    st.error("🚨 SUSPICIOUS (High Confidence) — Clear anomalies detected")
                else:
                    st.warning("⚠️ SUSPICIOUS (Low Confidence) — Unusual pattern detected, manual review recommended")
            else:
                if all(v >= 0.5 for v in conf.values() if v > 0):
                    st.success("✅ GENUINE (High Confidence) — No anomalies detected")
                else:
                    st.success("✅ LIKELY GENUINE — No anomalies detected, but OCR confidence was low")

            if prediction == 1 and reasons:
                st.subheader("🔎 Reasons Flagged")
                for r in reasons:
                    st.warning(r)

            st.subheader("Field Analysis")
            field_labels = {"vendor": "Vendor Name", "date": "Transaction Date", "total": "Total Amount"}
            for field_name, value in fields.items():
                label = field_labels[field_name]
                if value is None:
                    st.warning(f"⚠️ {label}: MISSING")
                else:
                    st.write(f"✅ {label}: {value}")

            # Show annotated image below results
            if prediction == 1 and st.session_state.get("annotated_image"):
                st.divider()
                st.subheader("🖼️ Annotated Receipt")
                st.image(st.session_state["annotated_image"],
                         caption="Red boxes show detected field locations",
                         use_container_width=True)

    else:
        st.info("Upload a receipt image to begin analysis.")