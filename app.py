import os
import json
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER      = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_FILE_SIZE      = 16 * 1024 * 1024

app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, GlobalMaxPooling2D,
    Dropout, BatchNormalization, Concatenate
)

print("Loading model...")
base = EfficientNetB0(weights=None, include_top=False, input_shape=(260, 260, 3))
x   = base.output
avg = GlobalAveragePooling2D()(x)
mx  = GlobalMaxPooling2D()(x)
x   = Concatenate()([avg, mx])
x   = BatchNormalization()(x)
x   = Dense(512, activation='relu')(x)
x   = Dropout(0.5)(x)
x   = Dense(256, activation='relu')(x)
x   = Dropout(0.4)(x)
x   = Dense(128, activation='relu')(x)
x   = Dropout(0.3)(x)
out = Dense(5, activation='softmax')(x)
model = Model(inputs=base.input, outputs=out)
import h5py
with h5py.File("model/weights.h5", "r") as f:
    weights = [f[f"weight_{i}"][()] for i in range(len(f.keys()))]
model.set_weights(weights)
print("Model loaded successfully.")

with open("model/class_indices.json", "r") as f:
    class_indices = json.load(f)

index_to_class = {v: k for k, v in class_indices.items()}

CLASS_INFO = {
    "0_No_DR": {
        "label":       "No Diabetic Retinopathy",
        "description": "No signs of diabetic retinopathy detected in this retinal image.",
        "advice":      "Continue regular eye examinations as recommended by your doctor.",
        "severity":    "none"
    },
    "1_Mild": {
        "label":       "Mild Diabetic Retinopathy",
        "description": "Early stage DR. Small microaneurysms are present in the retinal vessels.",
        "advice":      "Schedule an ophthalmology appointment and focus on blood sugar control.",
        "severity":    "mild"
    },
    "2_Moderate": {
        "label":       "Moderate Diabetic Retinopathy",
        "description": "Some blood vessels that nourish the retina are now blocked or leaking fluid.",
        "advice":      "Prompt medical consultation is recommended. Strict blood sugar management is essential.",
        "severity":    "moderate"
    },
    "3_Severe": {
        "label":       "Severe Diabetic Retinopathy",
        "description": "Many blood vessels are blocked, depriving large areas of the retina of blood supply.",
        "advice":      "Immediate ophthalmologist visit is required. High risk of vision loss without treatment.",
        "severity":    "severe"
    },
    "4_Proliferative": {
        "label":       "Proliferative Diabetic Retinopathy",
        "description": "The most advanced stage. Abnormal new blood vessels are growing on the retina.",
        "advice":      "Urgent medical attention required. Laser treatment may be needed immediately.",
        "severity":    "critical"
    }
}

IMAGE_SIZE = 260


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def is_retinal_image(image_path):
    """
    Detect whether an uploaded image is a retinal fundus photograph.
    Uses HoughCircles to detect the characteristic circular retinal region.
    Falls back to color and brightness analysis for tightly cropped images.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False

        height, width = img.shape[:2]
        gray          = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Reject blank or pure white images
        if np.mean(gray) < 5:
            return False
        if np.mean(gray) > 245:
            return False

        # Primary check: circle detection
        # Every fundus image has one large circular bright region
        blurred    = cv2.GaussianBlur(gray, (9, 9), 2)
        min_radius = int(min(width, height) * 0.20)
        max_radius = int(min(width, height) * 0.98)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min(width, height) * 0.3,
            param1=50,
            param2=25,
            minRadius=min_radius,
            maxRadius=max_radius
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            cx, cy, r      = circles[0]
            center_x_ratio = abs(cx - width  / 2) / (width  / 2)
            center_y_ratio = abs(cy - height / 2) / (height / 2)
            if center_x_ratio < 0.50 and center_y_ratio < 0.50:
                return True

        # Fallback: color analysis on bright pixels
        bright_mask = gray > 30
        if np.sum(bright_mask) < 1000:
            return False

        r_mean = np.mean(img[:, :, 2].astype(float)[bright_mask])
        g_mean = np.mean(img[:, :, 1].astype(float)[bright_mask])
        b_mean = np.mean(img[:, :, 0].astype(float)[bright_mask])

        if b_mean > r_mean * 1.5:
            return False
        if g_mean > r_mean * 1.8:
            return False

        # Fallback: center must be brighter than corners
        center_region = gray[height // 4: 3 * height // 4,
                             width  // 4: 3 * width  // 4]
        corner_mean = (
            np.mean(gray[:height // 8,          :width  // 8]) +
            np.mean(gray[:height // 8,  7 * width  // 8:   ]) +
            np.mean(gray[7 * height // 8:,       :width  // 8]) +
            np.mean(gray[7 * height // 8:, 7 * width  // 8:])
        ) / 4

        if np.mean(center_region) > corner_mean * 1.3:
            return True

        return False

    except Exception as e:
        print(f"Retinal check error: {e}")
        return True


def preprocess_image(image_path):
    """
    Prepare image for EfficientNetB0 prediction.
    Must match preprocessing used during training exactly.
    """
    img       = Image.open(image_path).convert("RGB")
    img       = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def run_prediction(image_path):
    """Run model inference and return class, confidence, all probabilities."""
    img_array       = preprocess_image(image_path)
    predictions     = model.predict(img_array, verbose=0)
    probs           = predictions[0]
    predicted_index = int(np.argmax(probs))
    confidence      = float(np.max(probs))
    predicted_class = index_to_class[predicted_index]
    return predicted_class, confidence, probs


# ---------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------

@app.route("/")
def index():
    """Landing page with DR information."""
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    GET  — serve the prediction page HTML.
    POST — receive uploaded image, run prediction, return JSON.
    Both actions share one route to avoid Flask route conflicts.
    """
    if request.method == "GET":
        return render_template("predict.html")

    # POST — handle image upload and prediction
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Please upload PNG or JPG."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    if not is_retinal_image(filepath):
        os.remove(filepath)
        return jsonify({
            "error":   "invalid_image",
            "message": "This does not appear to be a retinal fundus image. Please upload a retinal photograph taken with a fundus camera."
        }), 400

    try:
        predicted_class, confidence, probs = run_prediction(filepath)

        if confidence < 0.45:
            os.remove(filepath)
            return jsonify({
                "error":   "invalid_image",
                "message": "The system could not analyze this image with sufficient confidence. Please upload a clearer retinal fundus photograph."
            }), 400

        class_info = CLASS_INFO[predicted_class]

        return jsonify({
            "success":     True,
            "prediction":  class_info["label"],
            "description": class_info["description"],
            "advice":      class_info["advice"],
            "severity":    class_info["severity"],
            "confidence":  round(confidence * 100, 1),
            "image_url":   f"/static/uploads/{filename}"
        })

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)
        print(f"Prediction error: {e}")
        return jsonify({"error": "Prediction failed. Please try again."}), 500


@app.route("/compare")
def compare_page():
    """Visual comparison of healthy vs diabetic retina."""
    return render_template("compare.html")


@app.route("/blog")
def blog_page():
    """Recent research and blog posts about DR."""
    return render_template("blog.html")


if __name__ == "__main__":
    print("Server running at: http://localhost:5001")
    app.run(debug=True, host="0.0.0.0", port=5001)