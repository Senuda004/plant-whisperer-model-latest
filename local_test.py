import os
import sys

# Block ALL output from TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
warnings.filterwarnings('ignore')

# Redirect stderr to suppress Keras/TF messages
import io
sys.stderr = io.StringIO()

import tensorflow as tf
import numpy as np
from PIL import Image

# Restore stderr
sys.stderr = sys.__stderr__

# Load model SILENTLY
model = tf.keras.models.load_model("plant_whisperer_final.keras", compile=False)

# Predict
img = Image.open("test_plant.jpg").convert('RGB').resize((224, 224))
img_array = np.expand_dims(np.array(img), axis=0)
img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

predictions = model.predict(img_array, verbose=0)

# Results
classes = ["healthy", "high_light", "low_light", "under_water"]
idx = int(np.argmax(predictions[0]))
conf = float(predictions[0][idx])

# Print ONLY the result
print(f"\nPREDICTION: {classes[idx]}")
print(f"CONFIDENCE: {conf*100:.2f}%\n")