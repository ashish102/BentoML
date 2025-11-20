import requests
import json

# Test the health endpoint
print("Testing health endpoint...")
response = requests.post("http://localhost:3000/health", json={})
print(f"Health: {response.status_code} - {response.json()}")

# Test the predict endpoint - JSON should match PredictionInput directly
print("\nTesting predict endpoint...")
test_data = {"input_data": {
    "numeric_feature1": 45.5,
    "numeric_feature2": 23.8,
    "numeric_feature3": 95.0,
    "categorical_feature1": "A",
    "categorical_feature2": "X"
}}
print(f"Sending data: {json.dumps(test_data, indent=2)}")
response = requests.post("http://localhost:3000/predict", json=test_data)
print(f"Predict: {response.status_code}")
if response.status_code == 200:
    print(f"Prediction: {response.json()}")
else:
    print(f"Error: {response.text}")
    try:
        error_detail = response.json()
        print(f"Error detail: {json.dumps(error_detail, indent=2)}")
    except:
        pass

# Test batch prediction - JSON should match BatchPredictionInput directly
print("\nTesting batch predict endpoint...")
batch_data = {"input_data": {
        "instances": [
            {
                "numeric_feature1": 45.5,
                "numeric_feature2": 23.8,
                "numeric_feature3": 95.0,
                "categorical_feature1": "A",
                "categorical_feature2": "X"
            },
            {
                "numeric_feature1": 55.2,
                "numeric_feature2": 26.5,
                "numeric_feature3": 105.5,
                "categorical_feature1": "B",
                "categorical_feature2": "Y"
            }
        ]
    }
}
print(f"Sending data: {json.dumps(batch_data, indent=2)}")
response = requests.post("http://localhost:3000/predict_batch", json=batch_data)
print(f"Batch Predict: {response.status_code}")
if response.status_code == 200:
    print(f"Predictions: {response.json()}")
else:
    print(f"Error: {response.text}")
    try:
        error_detail = response.json()
        print(f"Error detail: {json.dumps(error_detail, indent=2)}")
    except:
        pass
