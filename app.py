
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)

# Security limits
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20000000

# Trained CNN model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "cat_dog_model.keras"),
    compile=False
)

@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "File must be smaller than 5 MB."}), 413

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({"error": "Please select an image."}), 400

    try:
        with Image.open(file.stream) as image:

            if image.format not in ["JPEG", "PNG", "WEBP"]:
                return jsonify({
                    "error": "Only JPG, PNG and WEBP images are allowed."
                }), 400

            width, height = image.size

            if width < 32 or height < 32:
                return jsonify({
                    "error": "Image dimensions are too small."
                }), 400

            if width * height > 20000000:
                return jsonify({
                    "error": "Image dimensions are too large."
                }), 400

            image = image.convert("RGB")
            image = image.resize((128, 128))
            image_array = np.array(image, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

        prediction = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        label = "Dog" if prediction >= 0.5 else "Cat"

        confidence = (
            prediction if label == "Dog" else 1 - prediction
        )

        return jsonify({
            "label": label,
            "confidence": round(confidence * 100, 2)
        })

    except (UnidentifiedImageError, OSError, ValueError,
            Image.DecompressionBombError):
        return jsonify({
            "error": "Invalid or corrupted image."
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Unable to classify image."
        }), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
