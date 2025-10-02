from flask import Flask, request, jsonify
import cv2
import numpy as np
import pytesseract
from PIL import Image
import io
import re
from dateutil import parser as dateparser

app = Flask(__name__)

# --- Date patterns we want to detect (DD/MM/YYYY, YYYY-MM-DD, etc.)
DATE_PATTERNS = [
    r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})\b',
    r'\b(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})\b',
    r'\b(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b',
]

def preprocess_image_bytes(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    th = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY,11,2)
    return th

def extract_text_from_image(image_bytes):
    th = preprocess_image_bytes(image_bytes)
    pil = Image.fromarray(th)
    text = pytesseract.image_to_string(pil, lang='eng')
    return text

def find_dates(text):
    candidates = []
    for pat in DATE_PATTERNS:
        for m in re.findall(pat, text):
            try:
                dt = dateparser.parse(m, dayfirst=True, fuzzy=True)
                candidates.append(dt)
            except Exception:
                continue
    return candidates

@app.route("/")
def home():
    return "FoodSaver Backend is Running ✅"

@app.route("/api/scan", methods=["POST"])
def scan():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    f = request.files["image"]
    img_bytes = f.read()

    # Run OCR
    ocr_text = extract_text_from_image(img_bytes)
    dates = find_dates(ocr_text)

    expiry = None
    if dates:
        expiry = max(dates)  # latest date as expiry

    return jsonify({
        "ocr_text": ocr_text,
        "dates_found": [d.isoformat() for d in dates],
        "expiry": expiry.isoformat() if expiry else None
    })

if __name__ == "__main__":
    app.run(debug=True)
