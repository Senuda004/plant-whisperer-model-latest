import base64
import os
import numpy as np
import tensorflow as tf
from io import BytesIO
from PIL import Image
import cv2
import traceback

from flask import Flask, request, jsonify

# ================= CONFIG =================
MODEL_PATH = os.path.join(os.environ.get("LAMBDA_TASK_ROOT", ""), "plant_whisperer_final.keras")
CLASS_NAMES = ["healthy", "high_light", "low_light", "under_water"]
IMG_SIZE = (224, 224)

BACKBONE_NAME = "resnet50"

# ================= LOAD MODEL =================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✓ Model loaded successfully")
print("Top-level layers:", [l.name for l in model.layers])

# Extract the backbone (feature extractor) for Grad-CAM
backbone = model.get_layer(BACKBONE_NAME)

# Extract all layers after the backbone (the classification head)
backbone_index = [i for i, l in enumerate(model.layers) if l.name == BACKBONE_NAME][0]
head_layers = model.layers[backbone_index + 1 :]

print("Head layers:", [l.name for l in head_layers])

app = Flask(__name__)

# ================= GRAD-CAM =================

def forward_head(x, training=False):
    """
    Forward pass through the model head layers in correct order.
    Works even if you change the head later.
    """
    for layer in head_layers:
        # Some layers (Dropout, BatchNorm) accept training parameter
        try:
            x = layer(x, training=training)
        except TypeError:
            x = layer(x)
    return x


def compute_gradcam(img_array):
    """
    Notebook-style Grad-CAM:
    - conv_outputs = backbone(img)
    - predictions = head(conv_outputs)
    - grads wrt conv_outputs
    """
    with tf.GradientTape() as tape:
        conv_outputs = backbone(img_array, training=False)
        tape.watch(conv_outputs)

        predictions = forward_head(conv_outputs, training=False)

        pred_index = tf.argmax(predictions[0])
        class_score = predictions[:, pred_index]

    # Compute gradients and pool them to get importance weights per channel
    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]  # (H, W, C)
    # Weight each feature map by its importance
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Apply ReLU and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy(), predictions, int(pred_index.numpy())


def overlay_heatmap(img_rgb, heatmap):
    # Resize and colorize heatmap
    heatmap = cv2.resize(heatmap, IMG_SIZE)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Blend original image with heatmap
    original_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.6, heatmap, 0.4, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def img_to_base64_png(img_rgb_uint8):
    # Convert numpy array to base64-encoded PNG
    buf = BytesIO()
    Image.fromarray(img_rgb_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ================= API =================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        image_base64 = data.get("image")
        include_gradcam = bool(data.get("include_gradcam", True))

        if not image_base64:
            return jsonify({"error": "No image provided"}), 400

        # Decode and preprocess image
        image_data = base64.b64decode(image_base64)
        img = Image.open(BytesIO(image_data)).convert("RGB")
        img = img.resize(IMG_SIZE)
        img_rgb = np.array(img).astype(np.uint8)

        # Apply ResNet50 preprocessing
        img_array = np.expand_dims(img_rgb, axis=0).astype(np.float32)
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

        # Compute Grad-CAM and predictions
        heatmap, predictions, class_idx = compute_gradcam(img_array)

        preds = predictions.numpy()[0].tolist()
        confidence = float(preds[class_idx])

        # Build response
        response = {
            "class_index": class_idx,
            "confidence": round(confidence, 4),
            "num_classes_model": len(preds),
            "num_classes_labels": len(CLASS_NAMES),
            "all_scores": {}
        }

        # Map predictions to class names if counts match
        if len(preds) == len(CLASS_NAMES):
            response["prediction"] = CLASS_NAMES[class_idx]
            response["all_scores"] = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
        else:
            # Fallback if class count mismatch
            response["prediction"] = f"class_{class_idx}"
            response["all_scores"] = {f"class_{i}": float(preds[i]) for i in range(len(preds))}
            response["warning"] = "CLASS_NAMES length does not match model output classes."

        if include_gradcam:
            overlay = overlay_heatmap(img_rgb, heatmap)
            response["gradcam_png_base64"] = img_to_base64_png(overlay)

        return jsonify(response)

    except Exception as e:
        print("ERROR:", str(e))
        traceback.print_exc()
        return jsonify({"error": "Internal Server Error", "details": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
