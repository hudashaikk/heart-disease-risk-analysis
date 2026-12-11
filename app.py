"""Heart disease risk predictor: Flask app serving the trained model."""
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
model = joblib.load("model.joblib")

# Must match the column order used in train_model.py
ORDER = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
         "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

# Fields shown on the form (display order can differ from ORDER)
FIELDS = [
    {"name": "age", "label": "Age", "unit": "years", "min": 18, "max": 100, "value": 54},
    {"name": "sex", "label": "Sex", "options": {1: "Male", 0: "Female"}},
    {"name": "cp", "label": "Chest pain type",
     "options": {0: "No symptoms", 1: "Atypical angina",
                 2: "Non-anginal pain", 3: "Typical angina"}},
    {"name": "trestbps", "label": "Resting blood pressure", "unit": "mm Hg",
     "min": 70, "max": 250, "value": 130},
    {"name": "chol", "label": "Cholesterol", "unit": "mg/dL",
     "min": 100, "max": 600, "value": 240},
    {"name": "fbs", "label": "Fasting blood sugar above 120 mg/dL",
     "options": {0: "No", 1: "Yes"}},
    {"name": "restecg", "label": "Resting ECG result",
     "options": {0: "Normal", 1: "ST-T wave abnormality",
                 2: "Left ventricular hypertrophy"}},
    {"name": "thalach", "label": "Maximum heart rate achieved", "unit": "bpm",
     "min": 60, "max": 220, "value": 150},
    {"name": "exang", "label": "Chest pain during exercise",
     "options": {0: "No", 1: "Yes"}},
    {"name": "oldpeak", "label": "ST depression after exercise", "unit": "mm",
     "min": 0, "max": 7, "step": 0.1, "value": 1.0},
    {"name": "slope", "label": "ST segment slope at peak exercise",
     "options": {0: "Upsloping", 1: "Flat", 2: "Downsloping"}},
    {"name": "ca", "label": "Major vessels coloured by fluoroscopy",
     "options": {0: "0", 1: "1", 2: "2", 3: "3"}},
    {"name": "thal", "label": "Thalassemia test result",
     "options": {1: "Fixed defect", 2: "Normal", 3: "Reversible defect"}},
]


def band(p):
    return "Low" if p < 0.33 else "Moderate" if p < 0.66 else "High"


@app.get("/")
def home():
    return render_template("index.html", fields=FIELDS)


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        row = {k: float(data[k]) for k in ORDER}
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill in every field with a number."), 400
    for f in FIELDS:
        if "min" in f and not f["min"] <= row[f["name"]] <= f["max"]:
            return jsonify(error=f"{f['label']} must be between "
                                 f"{f['min']} and {f['max']}."), 400
    p = float(model.predict_proba(pd.DataFrame([row], columns=ORDER))[0, 1])
    return jsonify(probability=round(p, 4), level=band(p))


if __name__ == "__main__":
    app.run(debug=True)