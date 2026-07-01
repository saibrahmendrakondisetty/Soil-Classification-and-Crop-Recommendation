from flask import Flask, request, jsonify, send_from_directory, render_template
import os
import uuid
import json
from PIL import Image
import numpy as np
import tensorflow as tf
import requests
import re

app = Flask(
    __name__,
    template_folder="../frontend",  # points to your HTML files
    static_folder="../frontend"     # points to CSS, JS, images if any
)

# Upload folder
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load SoilNet model
model = tf.keras.models.load_model("models/SoilNet.keras")

# Load soil data JSON and convert to dict for easy lookup
with open(os.path.join(os.path.dirname(__file__), "soil_data.json")) as f:
    soil_data = json.load(f)
soil_dict = {soil["soil_type"]: soil for soil in soil_data}

# -------------------- Helper Functions --------------------

def preprocess_image(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((224, 224))  # adjust based on your model input
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, 0)

def predict_soil(img_path):
    pred = model.predict(preprocess_image(img_path))
    CLASS_NAMES = ["Alluvial_Soil", "Arid_Soil", "Black_Soil", "Laterite_Soil", "Mountain_Soil", "Red_Soil", "Yellow_Soil"]
    soil_type = CLASS_NAMES[np.argmax(pred)]
    confidence = float(np.max(pred)) * 100

    if confidence < 50:
        return None, confidence
    return soil_type, confidence

def get_soil_info(soil_type):
    return soil_dict.get(soil_type)

def get_weather(lat, lon):
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,precipitation"
        "&daily=temperature_2m_max,precipitation_sum,relative_humidity_2m_max"
        "&forecast_days=16"
        "&timezone=auto"
    )

    response = requests.get(url, timeout=10)
    data = response.json()

    current = data.get("current", {})
    daily = data.get("daily", {})

    temps = [t for t in daily.get("temperature_2m_max", []) if t is not None]
    rains = [r for r in daily.get("precipitation_sum", []) if r is not None]
    hums  = [h for h in daily.get("relative_humidity_2m_max", []) if h is not None]

    forecast = {
        "avg_temp": sum(temps) / len(temps) if temps else 0,
        "avg_rain": sum(rains) / len(rains) if rains else 0,
        "avg_humidity": sum(hums) / len(hums) if hums else 0
    }

    return {
        "live": {
            "temperature": current.get("temperature_2m", 0),
            "humidity": current.get("relative_humidity_2m", 0),
            "rainfall": current.get("precipitation", 0)
        },
        "forecast": forecast
    }


def parse_range(text):
    if not text:
        return None, None
    numbers = re.findall(r"\d+\.?\d*", text)
    if len(numbers) >= 2:
        return float(numbers[0]), float(numbers[1])
    elif len(numbers) == 1:
        value = float(numbers[0])
        return value, value
    else:
        return None, None

def in_range(value, mn, mx):
    return mn <= value <= mx

def calculate_crop_score(weather, crop):
    score = 0
    t_min, t_max = parse_range(crop["ideal_temperature"])
    h_min, h_max = parse_range(crop["ideal_humidity"])
    r_min, r_max = parse_range(crop["ideal_rainfall"])

    live = weather["live"]
    forecast = weather["forecast"]

    if in_range(live["temperature"], t_min, t_max):
        score += 30
    if in_range(forecast["avg_temp"], t_min, t_max):
        score += 30
    if in_range(forecast["avg_rain"], r_min, r_max):
        score += 20
    if in_range(forecast["avg_humidity"], h_min, h_max):
        score += 20

    return score

# -------------------- FRONTEND ROUTES --------------------

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/Get Started")
def getstarted():
    return render_template("getstarted.html")

@app.route("/upload")
def upload():
    return render_template("upload.html")

@app.route("/crop")
def crop():
    return render_template("crop.html")

@app.route("/about")
def about():
    return render_template("about.html")
@app.route("/guidelines")
def guidelines():
    return render_template("guidelines.html")

# -------------------- BACKEND ROUTES --------------------

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    temp_name = f"{uuid.uuid4().hex}_{file.filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], temp_name)
    file.save(filepath)

    soil_type, soil_confidence = predict_soil(filepath)

    if soil_type is None:
        return jsonify({
            "error": "Uploaded image is not recognized as soil",
            "soil_confidence": f"{soil_confidence:.1f}%"
        }), 400

    soil_info = get_soil_info(soil_type)
    if soil_info is None:
        return jsonify({'error': 'Soil type not found'}), 500

    lat = float(request.form.get('lat', 0))
    lon = float(request.form.get('lon', 0))

    if not lat or not lon:
        return jsonify({'error': 'Location not provided'}), 400

    weather = get_weather(lat, lon)

    best_crop = None
    best_score = -1
    for crop in soil_info["recommended_crops"]:
        score = calculate_crop_score(weather, crop)
        if score > best_score:
            best_score = score
            best_crop = crop["name"]

    return jsonify({
        "soil_type": soil_info["soil_type"],
        "best_crop": best_crop,
        "confidence": best_score,
        "live_weather": weather["live"],
        "forecast_weather": weather["forecast"]
    })

# Serve uploaded images
@app.route('/uploads/<path:filename>')
def uploaded_images(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True)


















