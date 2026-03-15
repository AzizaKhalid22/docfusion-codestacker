"""
OCR-based field extractor for receipt images.
Uses EasyOCR with confidence filtering and regex patterns.
"""
import re
from datetime import datetime


# Confidence threshold — ignore low quality readings
CONF_THRESHOLD = 0.4

# Date patterns
DATE_PATTERNS = [
    r'\d{2}[-/]\d{2}[-/]\d{4}',          # dd/mm/yyyy or dd-mm-yyyy
    r'\d{4}[-/]\d{2}[-/]\d{2}',          # yyyy-mm-dd
    r'\d{2}[-/]\d{2}[-/]\d{2}',          # dd-mm-yy
    r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}',  # 9 Mar 2026
    r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}',  # Mar 9, 2026
    r'(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}',  # Mon 9 Mar 2026
]

# Total keywords to look for
TOTAL_KEYWORDS = ['total', 'grand total', 'amount due', 'total amount', 'tots']


def extract_fields_from_image(image_path, reader=None):
    if reader is None:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False)

    try:
        results = reader.readtext(image_path)
    except Exception as e:
        print(f"[ocr] Failed on {image_path}: {e}")
        return {"vendor": None, "date": None, "total": None,
                "confidence": {"vendor": 0, "date": 0, "total": 0}}

    all_lines = []
    filtered_lines = []

    for bbox, text, conf in results:
        y_pos = bbox[0][1]
        all_lines.append((y_pos, text.strip(), conf, bbox))
        if conf >= CONF_THRESHOLD:
            filtered_lines.append((y_pos, text.strip(), conf, bbox))

    all_lines.sort(key=lambda x: x[0])
    filtered_lines.sort(key=lambda x: x[0])

    vendor, vendor_conf, vendor_bbox = _extract_vendor(all_lines)
    date,   date_conf,   date_bbox   = _extract_date(filtered_lines)
    total,  total_conf,  total_bbox  = _extract_total(filtered_lines)

    return {
        "vendor": vendor,
        "date":   date,
        "total":  total,
        "confidence": {
            "vendor": round(vendor_conf, 2),
            "date":   round(date_conf,   2),
            "total":  round(total_conf,  2),
        },
        "bboxes": {
            "vendor": vendor_bbox,
            "date":   date_bbox,
            "total":  total_bbox,
        }
    }
def _extract_vendor(lines):
    for y_pos, text, conf, bbox in lines:
        if len(text) < 4:
            continue
        if sum(c.isdigit() for c in text) > len(text) * 0.5:
            continue
        text_lower = text.lower()
        if any(kw in text_lower for kw in ['lot', 'jalan', 'no.', 'floor', 'gst']):
            continue
        if conf >= 0.05:
            return text, conf, bbox
    return None, 0.0, None

def _extract_date(lines):
    for y_pos, text, conf, bbox in lines:
        for pattern in DATE_PATTERNS:
            match = re.search(pattern, text)
            if match:
                return match.group(), conf, bbox
    return None, 0.0, None


def _extract_total(lines):
    for i, (y_pos, text, conf, bbox) in enumerate(lines):
        text_lower = text.lower()
        if any(kw in text_lower for kw in TOTAL_KEYWORDS):
            number = _extract_number(text)
            if number:
                return number, conf, bbox
            if i + 1 < len(lines):
                number = _extract_number(lines[i+1][1])
                if number:
                    return number, lines[i+1][2], lines[i+1][3]

    numbers = []
    for y_pos, text, conf, bbox in lines:
        number = _extract_number(text)
        if number:
            try:
                numbers.append((float(number), number, conf, bbox))
            except:
                pass

    if numbers:
        best = max(numbers, key=lambda x: x[0])
        return best[1], best[2], best[3]

    return None, 0.0, None

def _extract_number(text):
    # Match monetary amounts with decimals preferably
    pattern = r'\d{1,4}(?:\.\d{1,2})'  # prefer numbers WITH decimals
    match = re.search(pattern, text)
    if match:
        return match.group().replace(",", "")
    return None