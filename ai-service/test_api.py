import requests
import base64
from io import BytesIO
from PIL import Image

# 1. Define the endpoint and the image to test
url = "http://localhost:8000/predict"
test_image_path = "10_left.jpg"

print(f"Sending {test_image_path} to {url}")

# 2. Send the POST request with the image file
with open(test_image_path, "rb") as img_file:
    files = {"image": (test_image_path, img_file, "image/jpeg")}
    response = requests.post(url, files=files)


# 3. Parse and display the results
if response.status_code == 200:
    data = response.json()

    print("\n--- Raw API Response ---")
    print(data)

    print("\n--- API Response ---")
    print(f"Prediction: {data['predictions']} (Class {data['severity_level']})")
    print(f"Confidence: {data['confidence_score']}%")
    print(f"Uncertainty:±{data['clinical_uncertainty']}%")

    # Extract and save the Base64 heatmap to verify it rendered correctly
    base64_str = data["heatmap_base64"].split(",")[1]
    image_data = base64.b64decode(base64_str)
    heatmap_img = Image.open(BytesIO(image_data))
    heatmap_img.save("test_heatmap_output.jpg")

    print("\nSuccess! Heatmap saved locally as 'test_heatmap_output.jpg")
else: 
    print(f"Error: {response.status_code}")
    print(response.text)