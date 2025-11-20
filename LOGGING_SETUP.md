# Logging Setup for BentoML Service

## Changes Made

1. **Added comprehensive logging** to the service:
   - Configured logging at DEBUG level
   - Added logging handlers for both stdout and stderr
   - Added explicit logging statements throughout the service
   - Added print statements to stderr for immediate visibility

2. **Logging Configuration**:
   - Logging level: DEBUG (most verbose)
   - Format: Timestamp, logger name, level, message
   - Handlers: Both stdout and stderr
   - BentoML logger also configured at DEBUG level

## How to Test

1. **Start the service**:
```bash
cd BentoML
.venv\Scripts\Activate.ps1
bentoml serve service:ModelService --host 0.0.0.0 --port 3000
```

2. **You should see logs** when:
   - Service starts (initialization logs)
   - Service receives requests (request logs)
   - Service processes predictions (prediction logs)
   - Service encounters errors (error logs with full traceback)

3. **Test via Swagger UI**:
   - Open http://localhost:3000/docs
   - Try the `/predict` endpoint
   - Check the terminal where the service is running for logs

4. **What to look for**:
   - `[PREDICT] Called at ...` - Should appear immediately when predict is called
   - `Received prediction request` - Should appear in logs
   - `Input data: ...` - Should show the input data (DEBUG level)
   - `Prediction successful: ...` - Should show the prediction result
   - Any error messages with full traceback

## If You Still Don't See Logs

1. **Check if the service is actually receiving requests**:
   - Look for the `[PREDICT] Called at ...` print statement
   - This goes to stderr and should always appear

2. **Check if there's an error before the function is called**:
   - Look for initialization errors
   - Look for import errors
   - Check if the service started successfully

3. **Verify the service is running**:
   - Check if http://localhost:3000/health works
   - Check if http://localhost:3000/docs shows the Swagger UI

4. **Check for silent failures**:
   - The logs should show any exceptions with full traceback
   - Look for `Error in predict:` messages

## Debugging Tips

1. **Increase verbosity**: The logging is already at DEBUG level, but you can also:
   - Check BentoML's internal logs
   - Check system logs
   - Use `--reload` flag for development

2. **Test directly in Python**:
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

3. **Check if there's a Pydantic validation error**:
   - The logs should show if the input data doesn't match the schema
   - Look for validation errors in the logs

## Next Steps

If logs still don't appear, the issue might be:
1. **BentoML version compatibility** - Pydantic models might not be fully supported
2. **Request not reaching the service** - Check network/firewall
3. **Service not starting correctly** - Check initialization logs
4. **Silent error in BentoML** - Check BentoML's internal error handling

