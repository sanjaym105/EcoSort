from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import os
import json
import keras

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# ---------------- LOAD MODEL ----------------
print("Loading model...")

model = tf.keras.models.load_model(
    "final_trained_model.h5",
    compile=False
)

print("Model loaded successfully!")

# ---------------- LOAD CLASSES ----------------
with open("classes.json", "r") as f:
    class_names = json.load(f)

print("Classes Loaded:", class_names)

# ---------------- HOME ROUTE ----------------
@app.route("/")
def home():

    return jsonify({
        "success": True,
        "message": "EcoSort AI Service Running"
    })

# ---------------- PREDICT ROUTE ----------------
@app.route("/predict", methods=["POST"])
def predict():

    print("FILES:", request.files)
    print("FORM:", request.form)

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "No image uploaded"
        }), 400

    file = request.files["image"]

    # Check empty filename
    if file.filename == "":
        return jsonify({
            "success": False,
            "message": "Empty filename"
        }), 400

    try:

        # Secure filename
        filename = secure_filename(file.filename)

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        # Save image
        file.save(filepath)

        # Read image
        image = cv2.imread(filepath)

        if image is None:
            return jsonify({
                "success": False,
                "message": "Invalid image"
            }), 400

        # ---------------- PREPROCESS ----------------
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(image, (160, 160))

        image = np.array(image, dtype=np.float32)

        image = preprocess_input(image)

        image = np.expand_dims(image, axis=0)

        # ---------------- PREDICT ----------------
        preds = model.predict(image)[0]

        # Temperature scaling
        temperature = 0.3

        preds = preds / temperature

        preds = np.exp(preds) / np.sum(np.exp(preds))

        # Best prediction
        top_index = np.argmax(preds)

        prediction = class_names[top_index]

        confidence = float(preds[top_index]) * 100

        # ---------------- SCORES ----------------
        scores = {}

        for i, class_name in enumerate(class_names):

            scores[class_name] = round(
                float(preds[i]) * 100,
                2
            )

        # ---------------- RESPONSE ----------------
        return jsonify({
            "success": True,
            "prediction": prediction,
            "confidence": round(confidence, 2),
            "scores": scores
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500

# ---------------- RUN ----------------
if __name__ == "__main__":

    print("Starting AI Service...")

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )