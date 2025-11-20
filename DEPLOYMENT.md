# BentoML Deployment Status

## Current Status

✅ **Model Training**: Completed successfully
- Model saved to `artifacts/model.pth`
- Categorical mappings saved to `artifacts/categorical_mappings.pkl`
- Model info saved to `artifacts/model_info.pkl`

✅ **Service Code**: Created and tested
- Service file: `service.py`
- Service works when called directly in Python
- Service endpoints: `/predict`, `/predict_batch`, `/health`

✅ **Service Running**: Service is running on port 3000
- Health endpoint: Working (returns 200 OK)
- Service accessible at: `http://localhost:3000`

⚠️ **API Endpoints**: Currently experiencing issues with HTTP requests
- Health endpoint works correctly
- Predict endpoints return 500 errors (service works when called directly)

## How to Use

### Start the Service

```bash
cd BentoML
.venv\Scripts\Activate.ps1
bentoml serve service:ModelService --host 0.0.0.0 --port 3000
```

### Test the Service Directly (Works)

```python
from service import ModelService, PredictionInput

service = ModelService()
test_input = PredictionInput(
    numeric_feature1=45.5,
    numeric_feature2=23.8,
    numeric_feature3=95.0,
    categorical_feature1="A",
    categorical_feature2="X"
)
result = service.predict(test_input)
print(f"Prediction: {result.prediction}")
```

### Test via HTTP (Currently has issues)

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "numeric_feature1": 45.5,
    "numeric_feature2": 23.8,
    "numeric_feature3": 95.0,
    "categorical_feature1": "A",
    "categorical_feature2": "X"
  }'
```

## Next Steps

The service code is correct and works when called directly. The HTTP endpoint issue might be related to:
1. BentoML version compatibility with Pydantic models
2. Request/response serialization
3. Server logs need to be checked for detailed error messages

To debug further:
1. Run the service in the foreground to see error logs
2. Check BentoML documentation for API changes in version 1.4
3. Consider using JSON input/output specs instead of Pydantic models

## Files Created

- `train_model.py` - Model training script
- `predict.py` - Model prediction utilities
- `service.py` - BentoML service definition
- `test_service.py` - Service testing script
- `requirements.txt` - Dependencies
- `artifacts/` - Saved model and mappings

