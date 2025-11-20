# BentoML PyTorch Model Deployment

This project demonstrates how to deploy a PyTorch model using BentoML with support for both numeric and categorical features.

## Setup

1. Install dependencies:
```bash
uv pip install -r requirements.txt
```

2. Train the model:
```bash
python train_model.py
```

This will create an `artifacts/` directory with:
- `model.pth` - Trained PyTorch model
- `model_info.pkl` - Model metadata
- `categorical_mappings.pkl` - Label encoders for categorical features
- `categorical_mappings.json` - Human-readable mapping

## Deploy with BentoML

### Start the Service

**Option 1: Using the startup script (Recommended)**
```powershell
.\start_service.ps1
```

This script will:
- Automatically kill any existing processes on port 3000
- Activate the virtual environment
- Start the BentoML service

**Option 2: Manual start**
```powershell
.venv\Scripts\Activate.ps1
bentoml serve service:ModelService --host 0.0.0.0 --port 3000
```

### Stop the Service

**Option 1: Using the stop script (Recommended)**
```powershell
.\stop_service.ps1
```

**Option 2: Press CTRL+C** in the terminal where the service is running

### Restart the Service

**Using the restart script (Recommended)**
```powershell
.\restart_service.ps1
```

This will automatically stop any existing services and start a new one.

### Troubleshooting Port Conflicts

If you encounter port conflicts (port 3000 already in use):

**Option 1: Use the aggressive kill script (Recommended)**
```powershell
.\kill_port.ps1 -Port 3000
.\start_service.ps1
```

**Option 2: Use the stop script first**
```powershell
.\stop_service.ps1
.\start_service.ps1
```

**Option 3: Manual cleanup**
```powershell
# Find processes on port 3000
netstat -ano | findstr :3000 | findstr LISTENING

# Kill specific process (replace <PID> with actual process ID)
taskkill /F /PID <PID> /T
```

**Note**: The scripts automatically handle port cleanup, including child processes. If processes persist, you may need to close terminal windows or restart your terminal.

### Service URLs

- **Service**: `http://localhost:3000`
- **Swagger UI**: `http://localhost:3000/docs`
- **Health Check**: `http://localhost:3000/health`

## API Endpoints

### Health Check
```bash
curl -X POST http://localhost:3000/health -H "Content-Type: application/json" -d "{}"
```

### Single Prediction
```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "input_data": {
      "numeric_feature1": 45.5,
      "numeric_feature2": 23.8,
      "numeric_feature3": 95.0,
      "categorical_feature1": "A",
      "categorical_feature2": "X"
    }
  }'
```

### Batch Prediction
```bash
curl -X POST http://localhost:3000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{
    "input_data": {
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
  }'
```

**Note**: The JSON payload must be wrapped in `{"input_data": {...}}` because BentoML 1.4 uses the function parameter name as the JSON key.

## Testing

Run the test script:
```bash
python test_service.py
```

## Model Features

- **Numeric Features**: `numeric_feature1`, `numeric_feature2`, `numeric_feature3`
- **Categorical Features**: `categorical_feature1` (A, B, C, D), `categorical_feature2` (X, Y, Z)

The model automatically encodes categorical features using the saved mappings before making predictions.

