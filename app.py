import json
import base64
import os
import numpy as np
import tensorflow as tf
from io import BytesIO
from PIL import Image

# 1. Align with notebook configuration
# Note: Ensure your model file is named 'plant_whisperer_final.keras' in your Docker folder
MODEL_PATH = os.path.join(os.environ.get('LAMBDA_TASK_ROOT', ''), "plant_whisperer_final.keras")
CLASS_NAMES = ["healthy", "high_light", "low_light", "under_water"]
IMG_SIZE = (224, 224)

# Load model once when the container starts
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✓ Model loaded successfully")

def lambda_handler(event, context):
    try:
        # Handle both direct execution and API Gateway (which strings the body)
        body = event.get('body', {})
        if isinstance(body, str):
            body = json.loads(body)
            
        image_base64 = body.get('image')
        if not image_base64:
            return {'statusCode': 400, 'body': json.dumps({'error': 'No image provided'})}

        # 2. Decode and convert to RGB
        image_data = base64.b64decode(image_base64)
        img = Image.open(BytesIO(image_data)).convert('RGB')
        
        # 3. Preprocess to match training notebook
        img = img.resize(IMG_SIZE)
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Use the specific ResNet50 preprocessing from the notebook
        # This handles the mean subtraction required for ResNet
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
        
        # 4. Predict
        # verbose=0 prevents log clutter in CloudWatch
        predictions = model.predict(img_array, verbose=0)
        
        # Since the model output layer uses 'softmax', we take the argmax directly
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'prediction': CLASS_NAMES[class_idx],
                'confidence': round(confidence, 4),
                'all_scores': {
                    CLASS_NAMES[i]: float(predictions[0][i]) 
                    for i in range(len(CLASS_NAMES))
                }
            })
        }
    except Exception as e:
        print(f"Error: {str(e)}")
        return {
            'statusCode': 500, 
            'body': json.dumps({'error': 'Internal Server Error', 'details': str(e)})
        }