# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import re
from urllib.parse import urlparse
import os

app = Flask(__name__)

# -------- Load model ----------
MODEL_PATH = "phishing_rf_model.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Place phishing_rf_model.pkl next to app.py")

model_data = joblib.load(MODEL_PATH)
model = model_data.get("model") if isinstance(model_data, dict) else model_data
FEATURE_NAMES = model_data.get("features", [
    "having_IPhaving_IP_Address", "URLURL_Length", "Shortining_Service",
    "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
    "having_Sub_Domain", "HTTPS_token"
]) if isinstance(model_data, dict) else [
    "having_IPhaving_IP_Address", "URLURL_Length", "Shortining_Service",
    "having_At_Symbol", "double_slash_redirecting", "Prefix_Suffix",
    "having_Sub_Domain", "HTTPS_token"
]

# -------- Feature extraction (match your dataset encoding) ----------
def having_ip(url: str) -> int:
    return 1 if re.search(r'(\d{1,3}\.){3}\d{1,3}', url) else -1

def url_length_feat(url: str) -> int:
    length = len(url)
    if length < 54:
        return 0
    elif 54 <= length <= 75:
        return 1
    else:
        return 2

def shortening_service(url: str) -> int:
    shorteners = ["bit.ly", "tinyurl.com", "goo.gl", "t.co"]
    return 1 if any(s in url.lower() for s in shorteners) else -1

def having_at_symbol(url: str) -> int:
    return 1 if "@" in url else -1

def double_slash_redirecting(url: str) -> int:
    # checks if there is '//' in path after domain
    path = urlparse(url).path or ""
    return 1 if "//" in path else -1

def prefix_suffix(url: str) -> int:
    domain = urlparse(url).netloc.lower()
    return 1 if "-" in domain else -1

def having_subdomain(url: str) -> int:
    domain = urlparse(url).netloc
    dots = domain.count(".")
    # map to dataset encoding: -1,0,1
    if dots == 1:
        return -1
    elif dots == 2:
        return 0
    else:
        return 1

def https_token(url: str) -> int:
    return 1 if url.lower().startswith("https://") else -1

def extract_features_same_as_dataset(url: str):
    """
    Return features in the exact order expected by the model (FEATURE_NAMES).
    """
    return [
        having_ip(url),
        url_length_feat(url),
        shortening_service(url),
        having_at_symbol(url),
        double_slash_redirecting(url),
        prefix_suffix(url),
        having_subdomain(url),
        https_token(url)
    ]

# -------- Routes ----------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get url from form
    url = request.form.get("url", "").strip()
    if not url:
        return render_template("index.html", error="Please enter a URL")

    # Minimal normalization: ensure scheme present
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url

    feats = extract_features_same_as_dataset(url)
    X = pd.DataFrame([feats], columns=FEATURE_NAMES)

    try:
        pred = model.predict(X)[0]
    except Exception as e:
        return render_template("index.html", error=f"Prediction error: {e}")

    # assume model was trained with 1=phishing, 0=legitimate
    label = "Phishing" if int(pred) == 1 else "Legitimate"
    feat_display = dict(zip(FEATURE_NAMES, feats))

    return render_template("index.html", url=url, prediction=label, features=feat_display)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json() or {}
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "no url provided"}), 400

    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "http://" + url

    feats = extract_features_same_as_dataset(url)
    X = pd.DataFrame([feats], columns=FEATURE_NAMES)

    try:
        pred = int(model.predict(X)[0])
    except Exception as e:
        return jsonify({"error": f"prediction failed: {e}"}), 500

    label = "phishing" if pred == 1 else "legitimate"
    return jsonify({"url": url, "prediction": label, "features": dict(zip(FEATURE_NAMES, feats))})

# -------- Main ----------
if __name__ == "__main__":
    # Use debug=True for local development only
    app.run(host="0.0.0.0", port=5000, debug=True)
