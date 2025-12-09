"""
Unit tests for predict.py module.

Tests cover:
- NeuralNetwork model architecture
- Model artifact loading
- Categorical feature encoding
- Prediction generation
- Error handling
"""
import pytest
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import LabelEncoder

from predict import (
    NeuralNetwork,
    load_artifacts,
    encode_categorical_features,
    predict
)


class TestNeuralNetwork:
    """Tests for NeuralNetwork class."""

    def test_neural_network_initialization(self):
        """Test neural network can be initialized with correct architecture."""
        model = NeuralNetwork(input_size=10, hidden_sizes=[64, 32], output_size=1)

        assert isinstance(model, nn.Module)
        assert model.model is not None

    def test_neural_network_forward_pass(self):
        """Test forward pass produces correct output shape."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        # Create sample input
        x = torch.randn(3, 5)  # Batch size 3, input size 5

        # Forward pass
        output = model(x)

        # Check output shape
        assert output.shape == (3, 1)

    def test_neural_network_single_sample(self):
        """Test forward pass with single sample."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        x = torch.randn(1, 5)
        output = model(x)

        assert output.shape == (1, 1)

    def test_neural_network_custom_hidden_layers(self):
        """Test neural network with custom hidden layer sizes."""
        model = NeuralNetwork(input_size=10, hidden_sizes=[128, 64, 32], output_size=1)

        x = torch.randn(2, 10)
        output = model(x)

        assert output.shape == (2, 1)

    def test_neural_network_output_is_tensor(self):
        """Test that output is a tensor."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        x = torch.randn(3, 5)
        output = model(x)

        assert isinstance(output, torch.Tensor)

    def test_neural_network_gradient_flow(self):
        """Test that gradients can flow through the network."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        x = torch.randn(3, 5, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()

        # Check that gradients were computed
        assert x.grad is not None


class TestLoadArtifacts:
    """Tests for load_artifacts function."""

    def test_load_artifacts_success(self, temp_artifacts_dir):
        """Test successful loading of all artifacts."""
        model, mappings, model_info = load_artifacts(temp_artifacts_dir)

        # Check model
        assert isinstance(model, NeuralNetwork)
        assert model.training is False  # Should be in eval mode

        # Check mappings
        assert isinstance(mappings, dict)
        assert 'categorical_feature1' in mappings
        assert 'categorical_feature2' in mappings

        # Check model_info
        assert 'input_size' in model_info
        assert 'numeric_columns' in model_info
        assert 'categorical_columns' in model_info
        assert model_info['input_size'] == 5

    def test_load_artifacts_missing_directory(self):
        """Test loading artifacts from non-existent directory."""
        with pytest.raises(FileNotFoundError):
            load_artifacts('/nonexistent/directory')

    def test_load_artifacts_missing_model_file(self, tmp_path):
        """Test loading artifacts when model.pth is missing."""
        artifacts_dir = tmp_path / "incomplete_artifacts"
        artifacts_dir.mkdir()

        # Create only model_info and mappings, but not model.pth
        model_info = {'input_size': 5, 'numeric_columns': [], 'categorical_columns': []}
        with open(artifacts_dir / "model_info.pkl", 'wb') as f:
            pickle.dump(model_info, f)

        mappings = {}
        with open(artifacts_dir / "categorical_mappings.pkl", 'wb') as f:
            pickle.dump(mappings, f)

        with pytest.raises(FileNotFoundError):
            load_artifacts(str(artifacts_dir))

    def test_load_artifacts_model_eval_mode(self, temp_artifacts_dir):
        """Test that loaded model is in evaluation mode."""
        model, _, _ = load_artifacts(temp_artifacts_dir)

        assert model.training is False

    def test_load_artifacts_correct_input_size(self, temp_artifacts_dir):
        """Test that model has correct input size after loading."""
        model, mappings, model_info = load_artifacts(temp_artifacts_dir)

        expected_input_size = len(model_info['numeric_columns']) + len(model_info['categorical_columns'])
        assert model_info['input_size'] == expected_input_size


class TestEncodeCategoricalFeatures:
    """Tests for encode_categorical_features function."""

    def test_encode_known_categories(self, sample_full_data, categorical_mappings):
        """Test encoding of known categorical values."""
        encoded_df = encode_categorical_features(sample_full_data, categorical_mappings)

        # Check that categorical columns are encoded as integers
        assert encoded_df['categorical_feature1'].dtype in [np.int32, np.int64]
        assert encoded_df['categorical_feature2'].dtype in [np.int32, np.int64]

        # Check that numeric columns are unchanged
        assert encoded_df['numeric_feature1'].dtype == np.float64

    def test_encode_preserves_dataframe_shape(self, sample_full_data, categorical_mappings):
        """Test that encoding preserves DataFrame shape."""
        encoded_df = encode_categorical_features(sample_full_data, categorical_mappings)

        assert encoded_df.shape == sample_full_data.shape

    def test_encode_unknown_categories(self, categorical_mappings):
        """Test handling of unknown categorical values."""
        # Create data with unknown category
        df = pd.DataFrame({
            'categorical_feature1': ['A', 'UNKNOWN', 'B'],
            'categorical_feature2': ['X', 'Y', 'UNKNOWN']
        })

        encoded_df = encode_categorical_features(df, categorical_mappings)

        # Unknown categories should be encoded as -1
        assert encoded_df.loc[1, 'categorical_feature1'] == -1
        assert encoded_df.loc[2, 'categorical_feature2'] == -1

    def test_encode_empty_dataframe(self, categorical_mappings):
        """Test encoding empty DataFrame."""
        df = pd.DataFrame(columns=['categorical_feature1', 'categorical_feature2'])

        encoded_df = encode_categorical_features(df, categorical_mappings)

        assert len(encoded_df) == 0
        assert list(encoded_df.columns) == list(df.columns)

    def test_encode_partial_columns(self, categorical_mappings):
        """Test encoding when only some categorical columns are present."""
        df = pd.DataFrame({
            'categorical_feature1': ['A', 'B', 'C']
        })

        encoded_df = encode_categorical_features(df, categorical_mappings)

        # Should only encode the present column
        assert 'categorical_feature1' in encoded_df.columns
        assert encoded_df['categorical_feature1'].dtype in [np.int32, np.int64]

    def test_encode_does_not_modify_original(self, sample_full_data, categorical_mappings):
        """Test that encoding does not modify the original DataFrame."""
        original_values = sample_full_data['categorical_feature1'].copy()

        encoded_df = encode_categorical_features(sample_full_data, categorical_mappings)

        # Original should be unchanged
        pd.testing.assert_series_equal(sample_full_data['categorical_feature1'], original_values)

    def test_encode_consistent_mapping(self, categorical_mappings):
        """Test that encoding is consistent across multiple calls."""
        df1 = pd.DataFrame({'categorical_feature1': ['A', 'B', 'C']})
        df2 = pd.DataFrame({'categorical_feature1': ['A', 'B', 'C']})

        encoded_df1 = encode_categorical_features(df1, categorical_mappings)
        encoded_df2 = encode_categorical_features(df2, categorical_mappings)

        pd.testing.assert_frame_equal(encoded_df1, encoded_df2)


class TestPredict:
    """Tests for predict function."""

    def test_predict_single_sample(self, simple_neural_network):
        """Test prediction on a single sample."""
        model = simple_neural_network
        x = torch.randn(1, 5)

        predictions = predict(model, x)

        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (1,)

    def test_predict_batch(self, simple_neural_network):
        """Test prediction on a batch of samples."""
        model = simple_neural_network
        x = torch.randn(10, 5)

        predictions = predict(model, x)

        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (10,)

    def test_predict_model_in_eval_mode(self, simple_neural_network):
        """Test that model is set to eval mode during prediction."""
        model = simple_neural_network
        model.train()  # Set to training mode

        x = torch.randn(3, 5)
        predict(model, x)

        assert model.training is False

    def test_predict_no_gradient(self, simple_neural_network):
        """Test that predictions don't compute gradients."""
        model = simple_neural_network
        x = torch.randn(3, 5, requires_grad=True)

        predictions = predict(model, x)

        # Predictions should be detached from computation graph
        assert not torch.is_tensor(predictions) or not predictions.requires_grad

    def test_predict_deterministic(self, simple_neural_network):
        """Test that predictions are deterministic in eval mode."""
        model = simple_neural_network
        x = torch.randn(5, 5)

        predictions1 = predict(model, x)
        predictions2 = predict(model, x)

        np.testing.assert_array_equal(predictions1, predictions2)

    def test_predict_output_type(self, simple_neural_network):
        """Test that predictions are numpy arrays."""
        model = simple_neural_network
        x = torch.randn(3, 5)

        predictions = predict(model, x)

        assert isinstance(predictions, np.ndarray)
        assert predictions.dtype == np.float32 or predictions.dtype == np.float64

    def test_predict_with_different_batch_sizes(self, simple_neural_network):
        """Test predictions with various batch sizes."""
        model = simple_neural_network

        for batch_size in [1, 5, 10, 32, 100]:
            x = torch.randn(batch_size, 5)
            predictions = predict(model, x)
            assert len(predictions) == batch_size


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_load_and_predict_pipeline(self, temp_artifacts_dir, sample_full_data):
        """Test complete pipeline from loading to prediction."""
        # Load artifacts
        model, mappings, model_info = load_artifacts(temp_artifacts_dir)

        # Encode features
        encoded_df = encode_categorical_features(sample_full_data, mappings)

        # Prepare input
        feature_columns = model_info['numeric_columns'] + model_info['categorical_columns']
        X = encoded_df[feature_columns].values
        X_tensor = torch.FloatTensor(X)

        # Make predictions
        predictions = predict(model, X_tensor)

        # Verify output
        assert len(predictions) == len(sample_full_data)
        assert all(isinstance(p, (float, np.floating)) for p in predictions)

    def test_predict_with_unknown_categories(self, temp_artifacts_dir):
        """Test prediction pipeline with unknown categorical values."""
        model, mappings, model_info = load_artifacts(temp_artifacts_dir)

        # Create data with unknown categories
        df = pd.DataFrame({
            'numeric_feature1': [50.0],
            'numeric_feature2': [25.0],
            'numeric_feature3': [100.0],
            'categorical_feature1': ['UNKNOWN'],
            'categorical_feature2': ['X']
        })

        # Encode (unknown category becomes -1)
        encoded_df = encode_categorical_features(df, mappings)

        # Prepare and predict
        feature_columns = model_info['numeric_columns'] + model_info['categorical_columns']
        X = encoded_df[feature_columns].values
        X_tensor = torch.FloatTensor(X)

        predictions = predict(model, X_tensor)

        # Should still produce a prediction
        assert len(predictions) == 1
        assert isinstance(predictions[0], (float, np.floating))

    def test_batch_prediction_consistency(self, temp_artifacts_dir, batch_prediction_input):
        """Test that batch predictions are consistent."""
        model, mappings, model_info = load_artifacts(temp_artifacts_dir)

        # Convert to DataFrame
        df = pd.DataFrame(batch_prediction_input)

        # Encode
        encoded_df = encode_categorical_features(df, mappings)

        # Prepare features
        feature_columns = model_info['numeric_columns'] + model_info['categorical_columns']
        X = encoded_df[feature_columns].values
        X_tensor = torch.FloatTensor(X)

        # Make predictions multiple times
        predictions1 = predict(model, X_tensor)
        predictions2 = predict(model, X_tensor)

        # Should be identical
        np.testing.assert_array_equal(predictions1, predictions2)
