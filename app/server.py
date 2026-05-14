"""
EMNIST Classifier — Local Inference Server
Loads your trained model and serves predictions over HTTP.
The web app (index.html) talks to this server.

Requirements:
    pip install flask flask-cors torch torchvision pillow numpy

Run AFTER training:
    python server.py

Then open index.html in your browser.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from torchvision import transforms
import torchvision.transforms.functional as F
from PIL import Image
import numpy as np
import base64
import io

from model import EMNISTClassifier
from utils import load_config, get_device, load_checkpoint

app = Flask(__name__)
CORS(app)

cfg         = load_config(str(Path(__file__).parent.parent / "configs/config.yaml"))
MODEL_PATH  = str(Path(__file__).parent.parent / cfg["checkpoints"]["dir"] / cfg["checkpoints"]["filename"])
NUM_CLASSES = cfg["data"]["num_classes"]
device      = get_device()

from dataset import EMNIST_LABELS

# ── Load model ───────────────────────────────────────────────────────────────
print(f"Loading model from {MODEL_PATH}...")
model = EMNISTClassifier(
    num_classes   = NUM_CLASSES,
    conv_channels = cfg["model"]["conv_channels"],
    fc_hidden     = cfg["model"]["fc_hidden"],
    dropout_conv  = cfg["model"]["dropout_conv"],
    dropout_fc    = cfg["model"]["dropout_fc"],
).to(device)
ckpt = load_checkpoint(model, MODEL_PATH, device)
model.eval()
print(f"Model loaded! (val accuracy: {ckpt['val_acc']:.2f}%)")

# ── Image preprocessing ───────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

def preprocess_canvas(image_data_url: str) -> torch.Tensor:
    """
    Convert a base64 canvas PNG to a model-ready tensor.
    Must match the exact preprocessing applied in dataset.py during training.
    The EMNIST orientation fix in dataset.py is: hflip(rotate(img, -90))
    The inverse (to go from normal drawing to EMNIST space) is: rotate(hflip(x), 90)
    """
    # Strip the data URL header
    header, data = image_data_url.split(",", 1)
    image_bytes = base64.b64decode(data)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")

    # White background + grayscale
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    background.paste(image, mask=image.split()[3])
    image = background.convert("L")

    # Canvas draws white on black — invert so drawn pixels are bright
    arr = np.array(image)

    # Crop to bounding box + padding
    rows = np.any(arr > 10, axis=1)
    cols = np.any(arr > 10, axis=0)
    if rows.any() and cols.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        pad = 6
        rmin = max(0, rmin - pad)
        rmax = min(arr.shape[0] - 1, rmax + pad)
        cmin = max(0, cmin - pad)
        cmax = min(arr.shape[1] - 1, cmax + pad)
        image = Image.fromarray(arr[rmin:rmax+1, cmin:cmax+1])

    # Apply the EMNIST orientation transform to the drawing so it matches
    # what the model was trained on (raw EMNIST = rotated -90 then hflipped)
    image = F.rotate(image, -90)
    image = F.hflip(image)

    return transform(image).unsqueeze(0).to(device)


# ── API endpoint ─────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "No image provided"}), 400

        tensor = preprocess_canvas(data["image"])

        with torch.no_grad():
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1)[0]
            top5   = torch.topk(probs, 5)

        results = [
            {
                "label":      EMNIST_LABELS[idx.item()],
                "confidence": round(prob.item() * 100, 1),
            }
            for prob, idx in zip(top5.values, top5.indices)
        ]

        return jsonify({"predictions": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(device)})

if __name__ == "__main__":
    print("\nServer running at http://localhost:5000")
    print("Open index.html in your browser to start drawing!\n")
    app.run(host="0.0.0.0", port=5000, debug=False)