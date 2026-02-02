import requests
import base64

url = "http://13.61.19.142:5000/predict"

# Load image and convert to base64
with open("test_plant.jpg", "rb") as f:
    img_base64 = base64.b64encode(f.read()).decode()

response = requests.post(url, json={"image": img_base64})
print(response.json())
