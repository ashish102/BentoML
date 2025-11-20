import bentoml
from pydantic import BaseModel
import torch
import pandas as pd
import os
import logging
import sys
import traceback

# Configure logging - Set to DEBUG for detailed logs
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.StreamHandler(sys.stderr)
    ],
    force=True  # Force reconfiguration
)

# Get logger for this module
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Also configure BentoML's logger
logging.getLogger("bentoml").setLevel(logging.DEBUG)

# Log that logging is configured
logger.info("=" * 50)
logger.info("Logging configured - DEBUG level enabled")
logger.info("=" * 50)

# Import the model architecture and utility functions
from predict import load_artifacts, encode_categorical_features

class GenericBatchPredictionInput(BaseModel):
    """Batch input with model directory and list of feature dictionaries"""
    model_dir: str  # Directory name where the model is stored
    instances: list[dict[str, any]]  # List of feature dictionaries
    refresh: bool = False  # Optional: force reload model from disk even if cached

class PredictionOutput(BaseModel):
    prediction: float

class BatchPredictionOutput(BaseModel):
    predictions: list[float]

class HealthOutput(BaseModel):
    status: str
    models_loaded: int

class CacheManagementResponse(BaseModel):
    """Response for cache management operations"""
    status: str
    message: str
    cached_models: list[str]

@bentoml.service
class ModelService:
    def __init__(self):
        logger.info("Initializing ModelService...")
        # Dictionary to cache loaded models: {model_dir: (model, mappings, model_info)}
        self.models_cache = {}
        self.models_dir = 'artifacts'  # Base directory containing model subdirectories
        logger.info(f"ModelService initialized. Models base directory: {self.models_dir}")
    
    def _load_model(self, model_dir: str, refresh: bool = False):
        """Load a model from cache or disk
        
        Args:
            model_dir: Directory name where model is stored
            refresh: If True, force reload from disk even if cached
        """
        if model_dir in self.models_cache and not refresh:
            logger.info(f"Loading model '{model_dir}' from cache")
            return self.models_cache[model_dir]
        
        # Construct full path
        model_path = os.path.join(self.models_dir, model_dir)
        
        if not os.path.exists(model_path):
            error_msg = f"Model directory '{model_path}' not found."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        action = "reloading" if refresh and model_dir in self.models_cache else "loading"
        logger.info(f"{action.capitalize()} model from {model_path}...")
        try:
            model, mappings, model_info = load_artifacts(model_path)
            self.models_cache[model_dir] = (model, mappings, model_info)
            logger.info(f"Model '{model_dir}' {action}d successfully")
            logger.info(f"  - Input size: {len(model_info['numeric_columns'] + model_info['categorical_columns'])}")
            logger.info(f"  - Numeric columns: {model_info['numeric_columns']}")
            logger.info(f"  - Categorical columns: {model_info['categorical_columns']}")
            return model, mappings, model_info
        except Exception as e:
            logger.error(f"Error {action} model from {model_path}: {str(e)}", exc_info=True)
            raise
    
    def _process_batch(self, model_dir: str, instances: list[dict[str, any]], refresh: bool = False) -> list[float]:
        """Common logic to process a batch of instances for a given model
        
        Args:
            model_dir: Directory name where model is stored
            instances: List of feature dictionaries to process
            refresh: If True, force reload model from disk
        """
        # Load model (with optional refresh)
        model, mappings, model_info = self._load_model(model_dir, refresh=refresh)
        numeric_columns = model_info['numeric_columns']
        categorical_columns = model_info['categorical_columns']
        feature_columns = numeric_columns + categorical_columns
        
        try:
            logger.debug(f"Processing batch of {len(instances)} instances")
            
            # Create DataFrame
            df = pd.DataFrame(instances)
            logger.debug(f"DataFrame created: shape {df.shape}")
            
            # Validate that all required columns are present
            required_cols = set(feature_columns)
            provided_cols = set(df.columns)
            missing_cols = required_cols - provided_cols
            if missing_cols:
                error_msg = f"Missing required columns: {missing_cols}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            logger.debug("Encoding categorical features...")
            df_encoded = encode_categorical_features(df, mappings)
            logger.debug(f"Encoded DataFrame shape: {df_encoded.shape}")
            
            # Extract features in correct order
            X = df_encoded[feature_columns].values
            logger.debug(f"Features extracted: shape {X.shape}")
            
            # Convert to tensor
            X_tensor = torch.FloatTensor(X)
            
            # Make predictions
            logger.debug("Making predictions...")
            model.eval()
            with torch.no_grad():
                predictions = model(X_tensor).squeeze().detach().cpu().numpy()
            logger.debug(f"Raw predictions shape: {predictions.shape}")
            
            # Convert to list of floats
            if predictions.ndim == 0:
                predictions_list = [float(predictions)]
            else:
                predictions_list = [float(p) for p in predictions]
            
            logger.info(f"Batch processing successful: {len(predictions_list)} predictions")
            return predictions_list
            
        except Exception as e:
            error_msg = f"Error processing batch: {str(e)}"
            error_trace = traceback.format_exc()
            logger.error("=" * 70)
            logger.error("ERROR IN BATCH PROCESSING")
            logger.error(error_msg)
            logger.error(error_trace)
            logger.error("=" * 70)
            raise
    
    @bentoml.api(batchable=True, max_batch_size=32, max_latency_ms=100)
    def predict(self, input_data: list[GenericBatchPredictionInput]) -> list[list[float]]:
        """
        Batchable predict endpoint - accepts a list of inputs with model directory.
        BentoML automatically batches requests from multiple clients.
        
        IMPORTANT: Returns predictions grouped by request.
        Returns List[List[float]] where each inner list contains predictions for that request.
        This allows BentoML to correctly map responses back to individual client requests.
        
        Each input request can have multiple instances. Response structure mirrors input structure.
        Supports optional 'refresh' parameter to force model reload from disk.
        
        Accepts JSON in format:
        {"input_data":
            [
                {
                    "model_dir": "model_v1",
                    "instances": [
                        {
                            "numeric_feature1": 45.5,
                            "numeric_feature2": 23.8,
                            "numeric_feature3": 95.0,
                            "categorical_feature1": "A",
                            "categorical_feature2": "X"
                        },
                        ...
                    ],
                    "refresh": false
                },
                ...
            ]
        }
        Returns: [[pred1, pred2, ...], [pred3, pred4, ...], ...]
        where each inner list corresponds to one input request
        """
        print(f"\n{'='*70}", file=sys.stderr, flush=True)
        print(f"[PREDICT] CALLED AT {pd.Timestamp.now()}", file=sys.stderr, flush=True)
        print(f"[PREDICT] Number of requests: {len(input_data)}", file=sys.stderr, flush=True)
        for i, req in enumerate(input_data):
            print(f"[PREDICT] Request {i}: model_dir='{req.model_dir}', instances={len(req.instances)}, refresh={req.refresh}", file=sys.stderr, flush=True)
        print(f"{'='*70}\n", file=sys.stderr, flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        
        logger.info("=" * 70)
        logger.info("PREDICT ENDPOINT CALLED")
        logger.info(f"Number of requests in batch: {len(input_data)}")
        for i, req in enumerate(input_data):
            logger.info(f"  Request {i}: model_dir='{req.model_dir}', instances={len(req.instances)}, refresh={req.refresh}")
        logger.info("=" * 70)
        
        try:
            all_predictions = []
            
            # Process each request in order and maintain per-request prediction lists
            # This structure allows BentoML to map responses back to individual requests
            for req_idx, req in enumerate(input_data):
                model_dir = req.model_dir
                instances = req.instances
                refresh = req.refresh
                
                logger.info(f"Processing request {req_idx}: model '{model_dir}' with {len(instances)} instances (refresh={refresh})")
                
                # Process instances for this model (with optional refresh)
                predictions = self._process_batch(model_dir, instances, refresh=refresh)
                
                # Add as a separate list to maintain request boundaries
                all_predictions.append(predictions)
                logger.debug(f"Request {req_idx} predictions: {predictions}")
            
            total_preds = sum(len(p) for p in all_predictions)
            logger.info(f"Predict successful: {len(all_predictions)} requests, {total_preds} total predictions")
            print(f"[PREDICT] Requests processed: {len(all_predictions)}, Total predictions: {total_preds}", file=sys.stderr, flush=True)
            return all_predictions
            
        except Exception as e:
            error_msg = f"Error in predict: {str(e)}"
            error_trace = traceback.format_exc()
            logger.error("=" * 70)
            logger.error("ERROR IN PREDICT")
            logger.error(error_msg)
            logger.error(error_trace)
            logger.error("=" * 70)
            print(f"\n[PREDICT] ERROR: {error_msg}", file=sys.stderr, flush=True)
            print(f"[PREDICT] TRACEBACK:\n{error_trace}", file=sys.stderr, flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            raise
    
    @bentoml.api
    def clear_cache(self, model_dir: str | None = None) -> CacheManagementResponse:
        """
        Clear model cache.
        
        Args:
            model_dir: Optional - specific model to clear. If None, clears all models.
        
        Returns:
            Status and list of remaining cached models
        """
        logger.info(f"Clear cache requested for: {model_dir or 'ALL'}")
        
        try:
            if model_dir:
                if model_dir in self.models_cache:
                    del self.models_cache[model_dir]
                    message = f"Model '{model_dir}' cleared from cache"
                    logger.info(message)
                else:
                    message = f"Model '{model_dir}' not found in cache"
                    logger.warning(message)
            else:
                self.models_cache.clear()
                message = "All models cleared from cache"
                logger.info(message)
            
            cached_models = list(self.models_cache.keys())
            return CacheManagementResponse(
                status="success",
                message=message,
                cached_models=cached_models
            )
        except Exception as e:
            logger.error(f"Error clearing cache: {str(e)}", exc_info=True)
            raise
    
    @bentoml.api
    def list_cache(self) -> CacheManagementResponse:
        """
        List all cached models.
        
        Returns:
            List of model directories currently in cache
        """
        logger.info("List cache requested")
        cached_models = list(self.models_cache.keys())
        return CacheManagementResponse(
            status="success",
            message=f"Currently caching {len(cached_models)} model(s)",
            cached_models=cached_models
        )
    
    @bentoml.api
    def health(self) -> HealthOutput:
        """
        Health check endpoint.
        Returns: {"status": "OK", "models_loaded": <count>}
        """
        logger.info("Health check requested")
        return HealthOutput(status="OK", models_loaded=len(self.models_cache))
