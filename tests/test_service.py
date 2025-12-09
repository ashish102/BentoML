"""
Integration tests for service.py BentoML service.

Tests cover:
- Service initialization
- Model loading and caching
- Prediction endpoints (single and batch)
- Cache management
- Health checks
- Error handling
- Edge cases
"""
import pytest
import torch
import pandas as pd
import numpy as np
import os
import shutil

from service import (
    ModelService,
    GenericBatchPredictionInput,
    PredictionOutput,
    BatchPredictionOutput,
    HealthOutput,
    CacheManagementResponse
)


class TestModelServiceInitialization:
    """Tests for ModelService initialization."""

    def test_service_initialization(self):
        """Test that service can be initialized."""
        service = ModelService()

        assert service is not None
        assert hasattr(service, 'models_cache')
        assert hasattr(service, 'models_dir')

    def test_initial_cache_empty(self):
        """Test that cache is empty on initialization."""
        service = ModelService()

        assert len(service.models_cache) == 0

    def test_models_directory_set(self):
        """Test that models directory is set correctly."""
        service = ModelService()

        assert service.models_dir == 'artifacts'


class TestModelLoading:
    """Tests for _load_model method."""

    def test_load_model_success(self, mock_service_environment):
        """Test successful model loading."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        model, mappings, model_info = service._load_model(model_name)

        assert model is not None
        assert mappings is not None
        assert model_info is not None
        assert model_name in service.models_cache

    def test_load_model_caching(self, mock_service_environment):
        """Test that models are cached after loading."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # First load
        model1, _, _ = service._load_model(model_name)

        # Second load should use cache
        model2, _, _ = service._load_model(model_name)

        # Should be the same object from cache
        assert model1 is model2

    def test_load_model_refresh(self, mock_service_environment):
        """Test model refresh functionality."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Initial load
        service._load_model(model_name)
        assert model_name in service.models_cache

        # Refresh load
        model, mappings, model_info = service._load_model(model_name, refresh=True)

        assert model is not None
        assert model_name in service.models_cache

    def test_load_model_missing_directory(self):
        """Test loading from non-existent directory."""
        service = ModelService()
        service.models_dir = '/nonexistent'

        with pytest.raises(FileNotFoundError):
            service._load_model('nonexistent_model')

    def test_load_multiple_models(self, mock_service_environment, tmp_path):
        """Test loading multiple different models."""
        artifacts_base, model_name = mock_service_environment

        # Create a second model directory
        model2_dir = os.path.join(artifacts_base, "model_v2")
        shutil.copytree(os.path.join(artifacts_base, model_name), model2_dir)

        service = ModelService()
        service.models_dir = artifacts_base

        # Load both models
        service._load_model(model_name)
        service._load_model("model_v2")

        assert len(service.models_cache) == 2
        assert model_name in service.models_cache
        assert "model_v2" in service.models_cache


class TestProcessBatch:
    """Tests for _process_batch method."""

    def test_process_single_instance(self, mock_service_environment):
        """Test processing a single instance."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        instances = [{
            'numeric_feature1': 50.0,
            'numeric_feature2': 25.0,
            'numeric_feature3': 100.0,
            'categorical_feature1': 'A',
            'categorical_feature2': 'X'
        }]

        predictions = service._process_batch(model_name, instances)

        assert len(predictions) == 1
        assert isinstance(predictions[0], float)

    def test_process_multiple_instances(self, mock_service_environment, batch_prediction_input):
        """Test processing multiple instances."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        predictions = service._process_batch(model_name, batch_prediction_input)

        assert len(predictions) == len(batch_prediction_input)
        assert all(isinstance(p, float) for p in predictions)

    def test_process_batch_missing_columns(self, mock_service_environment):
        """Test error when required columns are missing."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Missing numeric_feature3
        instances = [{
            'numeric_feature1': 50.0,
            'numeric_feature2': 25.0,
            'categorical_feature1': 'A',
            'categorical_feature2': 'X'
        }]

        with pytest.raises(ValueError, match="Missing required columns"):
            service._process_batch(model_name, instances)

    def test_process_batch_with_refresh(self, mock_service_environment):
        """Test batch processing with model refresh."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        instances = [{
            'numeric_feature1': 50.0,
            'numeric_feature2': 25.0,
            'numeric_feature3': 100.0,
            'categorical_feature1': 'A',
            'categorical_feature2': 'X'
        }]

        predictions = service._process_batch(model_name, instances, refresh=True)

        assert len(predictions) == 1
        assert isinstance(predictions[0], float)

    def test_process_batch_unknown_category(self, mock_service_environment):
        """Test processing with unknown categorical values."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        instances = [{
            'numeric_feature1': 50.0,
            'numeric_feature2': 25.0,
            'numeric_feature3': 100.0,
            'categorical_feature1': 'UNKNOWN',
            'categorical_feature2': 'X'
        }]

        # Should handle unknown category (encoded as -1)
        predictions = service._process_batch(model_name, instances)

        assert len(predictions) == 1
        assert isinstance(predictions[0], float)


class TestPredictEndpoint:
    """Tests for predict endpoint."""

    def test_predict_single_request(self, mock_service_environment):
        """Test prediction with single request."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        result = service.predict(input_data)

        assert len(result) == 1
        assert len(result[0]) == 1
        assert isinstance(result[0][0], float)

    def test_predict_multiple_requests(self, mock_service_environment):
        """Test prediction with multiple requests."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            ),
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 55.0,
                    'numeric_feature2': 26.0,
                    'numeric_feature3': 105.0,
                    'categorical_feature1': 'B',
                    'categorical_feature2': 'Y'
                }]
            )
        ]

        result = service.predict(input_data)

        assert len(result) == 2
        assert all(len(pred_list) == 1 for pred_list in result)

    def test_predict_request_with_multiple_instances(self, mock_service_environment, batch_prediction_input):
        """Test prediction request with multiple instances."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=batch_prediction_input
            )
        ]

        result = service.predict(input_data)

        assert len(result) == 1
        assert len(result[0]) == len(batch_prediction_input)

    def test_predict_with_refresh(self, mock_service_environment):
        """Test prediction with refresh parameter."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }],
                refresh=True
            )
        ]

        result = service.predict(input_data)

        assert len(result) == 1
        assert len(result[0]) == 1

    def test_predict_caches_model(self, mock_service_environment):
        """Test that predict caches the model."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        service.predict(input_data)

        # Model should be cached
        assert model_name in service.models_cache

    def test_predict_invalid_model_directory(self):
        """Test prediction with invalid model directory."""
        service = ModelService()

        input_data = [
            GenericBatchPredictionInput(
                model_dir='nonexistent_model',
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        with pytest.raises(FileNotFoundError):
            service.predict(input_data)

    def test_predict_deterministic(self, mock_service_environment):
        """Test that predictions are deterministic."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        result1 = service.predict(input_data)
        result2 = service.predict(input_data)

        assert result1 == result2


class TestCacheManagement:
    """Tests for cache management endpoints."""

    def test_list_cache_empty(self):
        """Test listing cache when empty."""
        service = ModelService()

        response = service.list_cache()

        assert response.status == "success"
        assert len(response.cached_models) == 0

    def test_list_cache_with_models(self, mock_service_environment):
        """Test listing cache with loaded models."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Load a model
        service._load_model(model_name)

        response = service.list_cache()

        assert response.status == "success"
        assert len(response.cached_models) == 1
        assert model_name in response.cached_models

    def test_clear_cache_all(self, mock_service_environment):
        """Test clearing all cache."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Load a model
        service._load_model(model_name)
        assert len(service.models_cache) == 1

        # Clear all
        response = service.clear_cache()

        assert response.status == "success"
        assert len(response.cached_models) == 0
        assert len(service.models_cache) == 0

    def test_clear_cache_specific_model(self, mock_service_environment):
        """Test clearing specific model from cache."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Load a model
        service._load_model(model_name)
        assert model_name in service.models_cache

        # Clear specific model
        response = service.clear_cache(model_dir=model_name)

        assert response.status == "success"
        assert model_name not in service.models_cache

    def test_clear_cache_nonexistent_model(self):
        """Test clearing cache for non-existent model."""
        service = ModelService()

        response = service.clear_cache(model_dir='nonexistent')

        assert response.status == "success"
        assert "not found in cache" in response.message

    def test_clear_cache_multiple_models(self, mock_service_environment, tmp_path):
        """Test clearing one model while keeping others."""
        artifacts_base, model_name = mock_service_environment

        # Create second model
        model2_dir = os.path.join(artifacts_base, "model_v2")
        shutil.copytree(os.path.join(artifacts_base, model_name), model2_dir)

        service = ModelService()
        service.models_dir = artifacts_base

        # Load both models
        service._load_model(model_name)
        service._load_model("model_v2")
        assert len(service.models_cache) == 2

        # Clear only first model
        service.clear_cache(model_dir=model_name)

        assert len(service.models_cache) == 1
        assert "model_v2" in service.models_cache
        assert model_name not in service.models_cache


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_no_models(self):
        """Test health check with no loaded models."""
        service = ModelService()

        response = service.health()

        assert response.status == "OK"
        assert response.models_loaded == 0

    def test_health_with_loaded_models(self, mock_service_environment):
        """Test health check with loaded models."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Load a model
        service._load_model(model_name)

        response = service.health()

        assert response.status == "OK"
        assert response.models_loaded == 1


class TestEdgeCases:
    """Tests for edge cases and error conditions."""

    def test_predict_empty_instances(self, mock_service_environment):
        """Test prediction with empty instances list."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[]
            )
        ]

        result = service.predict(input_data)

        assert len(result) == 1
        assert len(result[0]) == 0

    def test_predict_extra_columns(self, mock_service_environment):
        """Test prediction with extra columns in input."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        instances = [{
            'numeric_feature1': 50.0,
            'numeric_feature2': 25.0,
            'numeric_feature3': 100.0,
            'categorical_feature1': 'A',
            'categorical_feature2': 'X',
            'extra_column': 'should_be_ignored'
        }]

        predictions = service._process_batch(model_name, instances)

        assert len(predictions) == 1
        assert isinstance(predictions[0], float)

    def test_predict_numeric_as_string(self, mock_service_environment):
        """Test prediction with numeric values as strings."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Pandas will convert string numbers to floats
        instances = [{
            'numeric_feature1': '50.0',
            'numeric_feature2': '25.0',
            'numeric_feature3': '100.0',
            'categorical_feature1': 'A',
            'categorical_feature2': 'X'
        }]

        predictions = service._process_batch(model_name, instances)

        assert len(predictions) == 1
        assert isinstance(predictions[0], float)

    def test_concurrent_predictions(self, mock_service_environment):
        """Test multiple prediction calls use cached model."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        input_data = [
            GenericBatchPredictionInput(
                model_dir=model_name,
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        # First call loads model
        service.predict(input_data)
        cache_size_after_first = len(service.models_cache)

        # Second call should use cache
        service.predict(input_data)
        cache_size_after_second = len(service.models_cache)

        assert cache_size_after_first == 1
        assert cache_size_after_second == 1

    def test_model_persistence_after_clear(self, mock_service_environment):
        """Test that model files still exist after clearing cache."""
        artifacts_base, model_name = mock_service_environment

        service = ModelService()
        service.models_dir = artifacts_base

        # Load and then clear
        service._load_model(model_name)
        service.clear_cache()

        # Should be able to load again
        model, mappings, model_info = service._load_model(model_name)

        assert model is not None
