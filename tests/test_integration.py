"""
End-to-end integration tests for the complete BentoML pipeline.

Tests cover:
- Complete training to prediction pipeline
- Model persistence and reloading
- Multi-model scenarios
- Real-world workflow simulations
"""
import pytest
import torch
import pandas as pd
import numpy as np
import os

from train_model import (
    generate_synthetic_data,
    create_categorical_mappings,
    encode_categorical_features as encode_train,
    NeuralNetwork,
    train_model,
    save_artifacts
)
from predict import load_artifacts, encode_categorical_features, predict
from service import ModelService, GenericBatchPredictionInput


class TestEndToEndPipeline:
    """End-to-end pipeline tests."""

    def test_complete_workflow(self, tmp_path):
        """
        Test complete workflow:
        1. Generate data
        2. Train model
        3. Save artifacts
        4. Load artifacts
        5. Make predictions
        """
        artifacts_dir = tmp_path / "artifacts"

        # Step 1: Generate data
        df = generate_synthetic_data(n_samples=200)
        assert len(df) == 200

        # Step 2: Train model
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        split_idx = int(0.8 * len(X))
        X_train = torch.FloatTensor(X[:split_idx])
        y_train = torch.FloatTensor(y[:split_idx])
        X_val = torch.FloatTensor(X[split_idx:])
        y_val = torch.FloatTensor(y[split_idx:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        # Step 3: Save artifacts
        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Step 4: Load artifacts
        loaded_model, loaded_mappings, loaded_info = load_artifacts(str(artifacts_dir))
        assert loaded_model is not None
        assert loaded_mappings is not None

        # Step 5: Make predictions
        test_data = pd.DataFrame({
            'numeric_feature1': [50.0],
            'numeric_feature2': [25.0],
            'numeric_feature3': [100.0],
            'categorical_feature1': ['A'],
            'categorical_feature2': ['X']
        })

        encoded_test = encode_categorical_features(test_data, loaded_mappings)
        X_test = encoded_test[numeric_columns + categorical_columns].values
        X_test_tensor = torch.FloatTensor(X_test)

        predictions = predict(loaded_model, X_test_tensor)

        assert len(predictions) == 1
        assert isinstance(predictions[0], (float, np.floating))

    def test_train_once_predict_many(self, tmp_path):
        """Test training once and making multiple predictions."""
        artifacts_dir = tmp_path / "artifacts"

        # Train model
        df = generate_synthetic_data(n_samples=200)
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Make multiple predictions
        loaded_model, loaded_mappings, loaded_info = load_artifacts(str(artifacts_dir))

        for i in range(10):
            test_data = pd.DataFrame({
                'numeric_feature1': [50.0 + i],
                'numeric_feature2': [25.0 + i * 0.5],
                'numeric_feature3': [100.0 + i * 2],
                'categorical_feature1': ['A'],
                'categorical_feature2': ['X']
            })

            encoded_test = encode_categorical_features(test_data, loaded_mappings)
            X_test = encoded_test[numeric_columns + categorical_columns].values
            X_test_tensor = torch.FloatTensor(X_test)

            predictions = predict(loaded_model, X_test_tensor)

            assert len(predictions) == 1
            assert isinstance(predictions[0], (float, np.floating))

    def test_service_with_trained_model(self, tmp_path):
        """Test BentoML service with trained model."""
        # Create artifacts directory structure
        base_artifacts = tmp_path / "artifacts"
        base_artifacts.mkdir()
        model_dir = base_artifacts / "model_v1"

        # Train and save model
        df = generate_synthetic_data(n_samples=200)
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(model_dir))

        # Test with service
        service = ModelService()
        service.models_dir = str(base_artifacts)

        input_data = [
            GenericBatchPredictionInput(
                model_dir="model_v1",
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


class TestMultiModelScenarios:
    """Tests for scenarios with multiple models."""

    def test_train_multiple_models(self, tmp_path):
        """Test training and using multiple model versions."""
        base_artifacts = tmp_path / "artifacts"
        base_artifacts.mkdir()

        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        # Train two different models
        for version in ['v1', 'v2']:
            model_dir = base_artifacts / f"model_{version}"

            df = generate_synthetic_data(n_samples=200)
            mappings = create_categorical_mappings(df, categorical_columns)
            df_encoded = encode_train(df, mappings)

            X = df_encoded[numeric_columns + categorical_columns].values
            y = df_encoded['target'].values

            X_train = torch.FloatTensor(X[:160])
            y_train = torch.FloatTensor(y[:160])
            X_val = torch.FloatTensor(X[160:])
            y_val = torch.FloatTensor(y[160:])

            # Use different architectures for each version
            if version == 'v1':
                model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
            else:
                model = NeuralNetwork(input_size=5, hidden_sizes=[32, 16], output_size=1)

            trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)
            save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(model_dir))

        # Verify both models exist
        assert (base_artifacts / "model_v1").exists()
        assert (base_artifacts / "model_v2").exists()

        # Load and use both models
        for version in ['v1', 'v2']:
            model_path = str(base_artifacts / f"model_{version}")
            loaded_model, loaded_mappings, loaded_info = load_artifacts(model_path)

            test_data = pd.DataFrame({
                'numeric_feature1': [50.0],
                'numeric_feature2': [25.0],
                'numeric_feature3': [100.0],
                'categorical_feature1': ['A'],
                'categorical_feature2': ['X']
            })

            encoded_test = encode_categorical_features(test_data, loaded_mappings)
            X_test = encoded_test[numeric_columns + categorical_columns].values
            X_test_tensor = torch.FloatTensor(X_test)

            predictions = predict(loaded_model, X_test_tensor)

            assert len(predictions) == 1

    def test_service_with_multiple_models(self, tmp_path):
        """Test service managing multiple models."""
        base_artifacts = tmp_path / "artifacts"
        base_artifacts.mkdir()

        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        # Create two models
        for version in ['v1', 'v2']:
            model_dir = base_artifacts / f"model_{version}"

            df = generate_synthetic_data(n_samples=200)
            mappings = create_categorical_mappings(df, categorical_columns)
            df_encoded = encode_train(df, mappings)

            X = df_encoded[numeric_columns + categorical_columns].values
            y = df_encoded['target'].values

            X_train = torch.FloatTensor(X[:160])
            y_train = torch.FloatTensor(y[:160])
            X_val = torch.FloatTensor(X[160:])
            y_val = torch.FloatTensor(y[160:])

            model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
            trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)
            save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(model_dir))

        # Use service with both models
        service = ModelService()
        service.models_dir = str(base_artifacts)

        # Predict with model v1
        input_v1 = [
            GenericBatchPredictionInput(
                model_dir="model_v1",
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        result_v1 = service.predict(input_v1)
        assert len(result_v1) == 1

        # Predict with model v2
        input_v2 = [
            GenericBatchPredictionInput(
                model_dir="model_v2",
                instances=[{
                    'numeric_feature1': 55.0,
                    'numeric_feature2': 26.0,
                    'numeric_feature3': 105.0,
                    'categorical_feature1': 'B',
                    'categorical_feature2': 'Y'
                }]
            )
        ]

        result_v2 = service.predict(input_v2)
        assert len(result_v2) == 1

        # Both models should be cached
        cache_response = service.list_cache()
        assert len(cache_response.cached_models) == 2


class TestRealWorldWorkflows:
    """Tests simulating real-world usage patterns."""

    def test_batch_prediction_workflow(self, tmp_path):
        """Test workflow with batch predictions."""
        artifacts_dir = tmp_path / "artifacts"

        # Train model
        df = generate_synthetic_data(n_samples=200)
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Load and make batch predictions
        loaded_model, loaded_mappings, loaded_info = load_artifacts(str(artifacts_dir))

        # Create batch of test data
        test_data = pd.DataFrame({
            'numeric_feature1': [45.5, 55.2, 60.1, 50.0, 52.5],
            'numeric_feature2': [23.8, 26.5, 27.2, 25.0, 24.5],
            'numeric_feature3': [95.0, 105.5, 110.2, 100.0, 98.0],
            'categorical_feature1': ['A', 'B', 'C', 'D', 'A'],
            'categorical_feature2': ['X', 'Y', 'Z', 'X', 'Y']
        })

        encoded_test = encode_categorical_features(test_data, loaded_mappings)
        X_test = encoded_test[numeric_columns + categorical_columns].values
        X_test_tensor = torch.FloatTensor(X_test)

        predictions = predict(loaded_model, X_test_tensor)

        assert len(predictions) == 5
        assert all(isinstance(p, (float, np.floating)) for p in predictions)

    def test_model_update_workflow(self, tmp_path):
        """Test workflow for updating a model."""
        artifacts_dir = tmp_path / "artifacts"

        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        # Train initial model
        df = generate_synthetic_data(n_samples=200)
        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Load and test initial model
        model1, mappings1, info1 = load_artifacts(str(artifacts_dir))
        test_input = torch.randn(1, 5)
        pred1 = predict(model1, test_input)

        # Retrain and update model
        df2 = generate_synthetic_data(n_samples=200)
        mappings2 = create_categorical_mappings(df2, categorical_columns)
        df_encoded2 = encode_train(df2, mappings2)

        X2 = df_encoded2[numeric_columns + categorical_columns].values
        y2 = df_encoded2['target'].values

        X_train2 = torch.FloatTensor(X2[:160])
        y_train2 = torch.FloatTensor(y2[:160])
        X_val2 = torch.FloatTensor(X2[160:])
        y_val2 = torch.FloatTensor(y2[160:])

        model2 = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model2 = train_model(model2, X_train2, y_train2, X_val2, y_val2, epochs=5)

        # Overwrite artifacts
        save_artifacts(trained_model2, mappings2, numeric_columns, categorical_columns, str(artifacts_dir))

        # Load updated model
        model_updated, mappings_updated, info_updated = load_artifacts(str(artifacts_dir))

        # Verify it's a different model (predictions should differ)
        pred2 = predict(model_updated, test_input)

        # Different training data should lead to different models
        assert pred1[0] != pred2[0]

    def test_concurrent_predictions_simulation(self, tmp_path):
        """Simulate concurrent predictions from multiple clients."""
        base_artifacts = tmp_path / "artifacts"
        base_artifacts.mkdir()
        model_dir = base_artifacts / "model_v1"

        # Train model
        df = generate_synthetic_data(n_samples=200)
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(model_dir))

        # Simulate multiple client requests
        service = ModelService()
        service.models_dir = str(base_artifacts)

        # Multiple requests arriving "simultaneously"
        requests = []
        for i in range(5):
            requests.append(
                GenericBatchPredictionInput(
                    model_dir="model_v1",
                    instances=[{
                        'numeric_feature1': 50.0 + i,
                        'numeric_feature2': 25.0 + i * 0.5,
                        'numeric_feature3': 100.0 + i * 2,
                        'categorical_feature1': 'A',
                        'categorical_feature2': 'X'
                    }]
                )
            )

        # Process all requests (simulating batching)
        result = service.predict(requests)

        # Verify each request got its prediction
        assert len(result) == 5
        assert all(len(pred) == 1 for pred in result)

        # Model should only be loaded once and cached
        assert len(service.models_cache) == 1


class TestErrorRecovery:
    """Tests for error handling and recovery."""

    def test_prediction_after_failed_load(self, tmp_path):
        """Test that service recovers after failed model load."""
        base_artifacts = tmp_path / "artifacts"
        base_artifacts.mkdir()

        service = ModelService()
        service.models_dir = str(base_artifacts)

        # Try to load non-existent model
        input_bad = [
            GenericBatchPredictionInput(
                model_dir="nonexistent",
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
            service.predict(input_bad)

        # Now create a valid model
        model_dir = base_artifacts / "model_v1"
        df = generate_synthetic_data(n_samples=200)
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_train(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)
        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(model_dir))

        # Should work now
        input_good = [
            GenericBatchPredictionInput(
                model_dir="model_v1",
                instances=[{
                    'numeric_feature1': 50.0,
                    'numeric_feature2': 25.0,
                    'numeric_feature3': 100.0,
                    'categorical_feature1': 'A',
                    'categorical_feature2': 'X'
                }]
            )
        ]

        result = service.predict(input_good)
        assert len(result) == 1
