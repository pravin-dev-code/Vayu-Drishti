from pathlib import Path

import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from torchvision import transforms

from models.cyclone_model import CycloneResNet


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "trained_models"
    / "cyclone_resnet18_finetuned.pth"
)

DEVICE = torch.device("cpu")

CATEGORY_MAP = {
    0: "D",
    1: "DD",
    2: "CS",
    3: "SCS",
    4: "VSCS",
    5: "SUCS"
}

app = Flask(__name__)
CORS(app)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

model = CycloneResNet(num_classes=6)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

print("Vayu-Drishti model loaded successfully!")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "project": "VAYU-DRISHTI",
        "status": "ML API is running",
        "model": "ResNet18 Multi-task Cyclone Model",
        "predictions": [
            "Cyclone category",
            "Wind speed"
        ]
    })


# --------------------------------------------------
# PREDICTION ROUTE
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return jsonify({
            "error": "Upload an image using the 'image' field."
        }), 400

    uploaded_file = request.files["image"]

    try:

        # Read image

        with Image.open(uploaded_file.stream) as image:

            image = image.convert("RGB")

            image_tensor = transform(image).unsqueeze(0)


        # Model prediction

        with torch.no_grad():

            image_tensor = image_tensor.to(DEVICE)

            category_output, wind_output = model(image_tensor)


        # Category prediction

        probabilities = torch.softmax(
            category_output,
            dim=1
        )

        confidence, predicted_category = torch.max(
            probabilities,
            dim=1
        )

        category = CATEGORY_MAP[predicted_category.item()]

        confidence = confidence.item() * 100


        # Wind speed prediction
        # Training target was divided by 100.

        wind_speed = wind_output.item() * 100


        # Response

        return jsonify({

            "cyclone_category": category,

            "category_confidence": round(confidence, 2),

            "wind_speed_knots": round(wind_speed, 2),

            "unit": "knots",

            "model": "ResNet18",

            "forecast_type": "Image-based intensity estimate",

            "warning": (
                "Experimental AI estimate. "
                "Not a validated operational cyclone forecast."
            )

        })


    except Exception as error:

        return jsonify({
            "error": f"Could not process image: {str(error)}"
        }), 400


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":
    import os

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        debug=False
    )