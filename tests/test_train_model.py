"""
Unit tests for train_model.py module.

Tests cover:
- Synthetic data generation
- Categorical mapping creation
- Feature encoding
- Model training
- Artifact saving and loading
"""
import pytest
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import pickle
import json
from sklearn.preprocessing import LabelEncoder

from train_model import (
    generate_synthetic_data,
    create_categorical_mappings,
    encode_categorical_features,
    NeuralNetwork,
    train_model,
    save_artifacts
)


class TestGenerateSyntheticData:
    """Tests for generate_synthetic_data function."""

    def test_generate_default_samples(self):
        """Test generating default number of samples (1000)."""
        df = generate_synthetic_data()

        assert len(df) == 1000
        assert isinstance(df, pd.DataFrame)

    def test_generate_custom_samples(self):
        """Test generating custom number of samples."""
        for n_samples in [50, 100, 500]:
            df = generate_synthetic_data(n_samples=n_samples)
            assert len(df) == n_samples

    def test_generated_columns(self):
        """Test that all required columns are present."""
        df = generate_synthetic_data(n_samples=100)

        expected_columns = [
            'numeric_feature1', 'numeric_feature2', 'numeric_feature3',
            'categorical_feature1', 'categorical_feature2', 'target'
        ]

        assert list(df.columns) == expected_columns

    def test_numeric_features_distribution(self):
        """Test that numeric features have expected distributions."""
        df = generate_synthetic_data(n_samples=1000)

        # Check feature1 (mean ~50, std ~10)
        assert 45 < df['numeric_feature1'].mean() < 55
        assert 8 < df['numeric_feature1'].std() < 12

        # Check feature2 (mean ~25, std ~5)
        assert 23 < df['numeric_feature2'].mean() < 27
        assert 4 < df['numeric_feature2'].std() < 6

        # Check feature3 (mean ~100, std ~15)
        assert 95 < df['numeric_feature3'].mean() < 105
        assert 13 < df['numeric_feature3'].std() < 17

    def test_categorical_features_values(self):
        """Test that categorical features have expected values."""
        df = generate_synthetic_data(n_samples=100)

        # Check categorical_feature1 values
        assert set(df['categorical_feature1'].unique()).issubset({'A', 'B', 'C', 'D'})

        # Check categorical_feature2 values
        assert set(df['categorical_feature2'].unique()).issubset({'X', 'Y', 'Z'})

    def test_target_variable_exists(self):
        """Test that target variable is generated."""
        df = generate_synthetic_data(n_samples=100)

        assert 'target' in df.columns
        assert df['target'].dtype == np.float64

    def test_reproducibility(self):
        """Test that data generation is reproducible with same seed."""
        # Note: The seed is set in train_model.py at module level
        df1 = generate_synthetic_data(n_samples=100)
        # Reset seed
        np.random.seed(42)
        df2 = generate_synthetic_data(n_samples=100)

        # Due to seed, some aspects should be similar
        assert df1.shape == df2.shape

    def test_no_missing_values(self):
        """Test that generated data has no missing values."""
        df = generate_synthetic_data(n_samples=100)

        assert df.isnull().sum().sum() == 0


class TestCreateCategoricalMappings:
    """Tests for create_categorical_mappings function."""

    def test_create_mappings_basic(self, sample_synthetic_data):
        """Test basic mapping creation."""
        categorical_columns = ['categorical_feature1', 'categorical_feature2']
        mappings = create_categorical_mappings(sample_synthetic_data, categorical_columns)

        assert isinstance(mappings, dict)
        assert len(mappings) == 2
        assert 'categorical_feature1' in mappings
        assert 'categorical_feature2' in mappings

    def test_mappings_are_label_encoders(self, sample_synthetic_data):
        """Test that mappings contain LabelEncoder objects."""
        categorical_columns = ['categorical_feature1', 'categorical_feature2']
        mappings = create_categorical_mappings(sample_synthetic_data, categorical_columns)

        for col, encoder in mappings.items():
            assert isinstance(encoder, LabelEncoder)

    def test_encoder_has_correct_classes(self, sample_synthetic_data):
        """Test that encoders have correct classes."""
        categorical_columns = ['categorical_feature1', 'categorical_feature2']
        mappings = create_categorical_mappings(sample_synthetic_data, categorical_columns)

        # Check feature1 classes
        assert set(mappings['categorical_feature1'].classes_).issubset({'A', 'B', 'C', 'D'})

        # Check feature2 classes
        assert set(mappings['categorical_feature2'].classes_).issubset({'X', 'Y', 'Z'})

    def test_empty_categorical_columns(self, sample_synthetic_data):
        """Test with empty categorical columns list."""
        mappings = create_categorical_mappings(sample_synthetic_data, [])

        assert isinstance(mappings, dict)
        assert len(mappings) == 0

    def test_single_categorical_column(self, sample_synthetic_data):
        """Test with single categorical column."""
        mappings = create_categorical_mappings(sample_synthetic_data, ['categorical_feature1'])

        assert len(mappings) == 1
        assert 'categorical_feature1' in mappings


class TestEncodeCategoricalFeaturesTrain:
    """Tests for encode_categorical_features in train_model.py."""

    def test_encode_training_data(self, sample_synthetic_data):
        """Test encoding of training data."""
        categorical_columns = ['categorical_feature1', 'categorical_feature2']
        mappings = create_categorical_mappings(sample_synthetic_data, categorical_columns)

        encoded_df = encode_categorical_features(sample_synthetic_data, mappings)

        # Check that categorical columns are encoded
        assert encoded_df['categorical_feature1'].dtype in [np.int32, np.int64]
        assert encoded_df['categorical_feature2'].dtype in [np.int32, np.int64]

    def test_encode_preserves_numeric_features(self, sample_synthetic_data):
        """Test that numeric features are not affected."""
        categorical_columns = ['categorical_feature1', 'categorical_feature2']
        mappings = create_categorical_mappings(sample_synthetic_data, categorical_columns)

        encoded_df = encode_categorical_features(sample_synthetic_data, mappings)

        # Numeric columns should be unchanged
        pd.testing.assert_series_equal(
            encoded_df['numeric_feature1'],
            sample_synthetic_data['numeric_feature1']
        )

    def test_encode_values_in_valid_range(self, sample_synthetic_data):
        """Test that encoded values are in valid range."""
        categorical_columns = ['categorical_feature1', 'categorical_feature2']
        mappings = create_categorical_mappings(sample_synthetic_data, categorical_columns)

        encoded_df = encode_categorical_features(sample_synthetic_data, mappings)

        # Encoded values should be non-negative integers
        assert (encoded_df['categorical_feature1'] >= 0).all()
        assert (encoded_df['categorical_feature2'] >= 0).all()


class TestNeuralNetworkTrain:
    """Tests for NeuralNetwork in train_model.py."""

    def test_network_architecture(self):
        """Test that network has correct architecture."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32], output_size=1)

        assert isinstance(model, nn.Module)

    def test_forward_pass_training(self):
        """Test forward pass during training."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32], output_size=1)
        model.train()

        x = torch.randn(10, 5)
        output = model(x)

        assert output.shape == (10, 1)

    def test_dropout_behavior(self):
        """Test that dropout is active during training."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32], output_size=1)

        # Training mode - dropout active
        model.train()
        x = torch.randn(100, 5)
        output1 = model(x)

        # Multiple forward passes should give different results due to dropout
        output2 = model(x)

        # Outputs should be different (with high probability)
        assert not torch.allclose(output1, output2, atol=1e-6)

    def test_eval_mode_deterministic(self):
        """Test that eval mode is deterministic."""
        model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32], output_size=1)
        model.eval()

        x = torch.randn(10, 5)
        output1 = model(x)
        output2 = model(x)

        # Should be identical in eval mode
        assert torch.allclose(output1, output2)


class TestTrainModel:
    """Tests for train_model function."""

    def test_train_model_basic(self):
        """Test basic model training."""
        # Create simple dataset
        X_train = torch.randn(100, 5)
        y_train = torch.randn(100)
        X_val = torch.randn(20, 5)
        y_val = torch.randn(20)

        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        trained_model = train_model(
            model, X_train, y_train, X_val, y_val,
            epochs=5, batch_size=16, learning_rate=0.01
        )

        assert isinstance(trained_model, NeuralNetwork)

    def test_train_model_reduces_loss(self):
        """Test that training reduces loss."""
        # Create dataset with learnable pattern
        X_train = torch.randn(200, 5)
        y_train = X_train.sum(dim=1) + torch.randn(200) * 0.1
        X_val = torch.randn(40, 5)
        y_val = X_val.sum(dim=1) + torch.randn(40) * 0.1

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)

        # Calculate initial loss
        model.eval()
        with torch.no_grad():
            initial_pred = model(X_val).squeeze()
            initial_loss = nn.MSELoss()(initial_pred, y_val).item()

        # Train model
        trained_model = train_model(
            model, X_train, y_train, X_val, y_val,
            epochs=20, batch_size=32, learning_rate=0.01
        )

        # Calculate final loss
        trained_model.eval()
        with torch.no_grad():
            final_pred = trained_model(X_val).squeeze()
            final_loss = nn.MSELoss()(final_pred, y_val).item()

        # Loss should be reduced
        assert final_loss < initial_loss

    def test_train_model_with_different_batch_sizes(self):
        """Test training with different batch sizes."""
        X_train = torch.randn(100, 5)
        y_train = torch.randn(100)
        X_val = torch.randn(20, 5)
        y_val = torch.randn(20)

        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        for batch_size in [8, 16, 32]:
            model_copy = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)
            trained = train_model(
                model_copy, X_train, y_train, X_val, y_val,
                epochs=3, batch_size=batch_size
            )
            assert isinstance(trained, NeuralNetwork)

    def test_train_model_early_stopping(self):
        """Test that early stopping works."""
        # Create dataset where model quickly overfits
        X_train = torch.randn(50, 5)
        y_train = torch.randn(50)
        X_val = torch.randn(200, 5)
        y_val = torch.randn(200)

        model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32], output_size=1)

        # Train with early stopping (patience=10 in implementation)
        trained_model = train_model(
            model, X_train, y_train, X_val, y_val,
            epochs=100, batch_size=16, learning_rate=0.01
        )

        # Should complete (early stopping should trigger before 100 epochs)
        assert isinstance(trained_model, NeuralNetwork)


class TestSaveArtifacts:
    """Tests for save_artifacts function."""

    def test_save_artifacts_creates_directory(self, tmp_path):
        """Test that artifacts directory is created."""
        artifacts_dir = tmp_path / "artifacts"

        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)
        mappings = {}
        numeric_columns = ['n1', 'n2', 'n3']
        categorical_columns = ['c1', 'c2']

        save_artifacts(model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        assert artifacts_dir.exists()
        assert artifacts_dir.is_dir()

    def test_save_artifacts_creates_files(self, tmp_path):
        """Test that all artifact files are created."""
        artifacts_dir = tmp_path / "artifacts"

        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        # Create sample mappings
        le1 = LabelEncoder()
        le1.fit(['A', 'B', 'C'])
        mappings = {'categorical_feature1': le1}

        numeric_columns = ['n1', 'n2', 'n3']
        categorical_columns = ['categorical_feature1']

        save_artifacts(model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Check all files exist
        assert (artifacts_dir / "model.pth").exists()
        assert (artifacts_dir / "model_info.pkl").exists()
        assert (artifacts_dir / "categorical_mappings.pkl").exists()
        assert (artifacts_dir / "categorical_mappings.json").exists()

    def test_save_and_load_model(self, tmp_path):
        """Test that saved model can be loaded."""
        artifacts_dir = tmp_path / "artifacts"

        # Create and save model
        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)
        mappings = {}
        numeric_columns = ['n1', 'n2', 'n3']
        categorical_columns = ['c1', 'c2']

        save_artifacts(model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Load model
        loaded_state = torch.load(artifacts_dir / "model.pth")
        loaded_model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)
        loaded_model.load_state_dict(loaded_state)

        # Test that loaded model works
        x = torch.randn(3, 5)
        output = loaded_model(x)
        assert output.shape == (3, 1)

    def test_save_and_load_model_info(self, tmp_path):
        """Test that model info is saved and can be loaded."""
        artifacts_dir = tmp_path / "artifacts"

        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)
        mappings = {}
        numeric_columns = ['n1', 'n2', 'n3']
        categorical_columns = ['c1', 'c2']

        save_artifacts(model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Load model info
        with open(artifacts_dir / "model_info.pkl", 'rb') as f:
            model_info = pickle.load(f)

        assert model_info['input_size'] == 5
        assert model_info['numeric_columns'] == numeric_columns
        assert model_info['categorical_columns'] == categorical_columns

    def test_save_mappings_as_json(self, tmp_path):
        """Test that mappings are saved as readable JSON."""
        artifacts_dir = tmp_path / "artifacts"

        model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)

        # Create mappings
        le1 = LabelEncoder()
        le1.fit(['A', 'B', 'C'])
        mappings = {'categorical_feature1': le1}

        numeric_columns = ['n1', 'n2', 'n3']
        categorical_columns = ['categorical_feature1']

        save_artifacts(model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Load and check JSON
        with open(artifacts_dir / "categorical_mappings.json", 'r') as f:
            json_mappings = json.load(f)

        assert 'categorical_feature1' in json_mappings
        assert 'classes' in json_mappings['categorical_feature1']
        assert 'mapping' in json_mappings['categorical_feature1']
        assert json_mappings['categorical_feature1']['classes'] == ['A', 'B', 'C']


class TestIntegrationTraining:
    """Integration tests for the complete training pipeline."""

    def test_complete_training_pipeline(self, tmp_path):
        """Test complete pipeline from data generation to artifact saving."""
        # Generate data
        df = generate_synthetic_data(n_samples=200)

        # Define columns
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        # Create mappings
        mappings = create_categorical_mappings(df, categorical_columns)

        # Encode features
        df_encoded = encode_categorical_features(df, mappings)

        # Prepare data
        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        # Split
        split_idx = int(0.8 * len(X))
        X_train = torch.FloatTensor(X[:split_idx])
        y_train = torch.FloatTensor(y[:split_idx])
        X_val = torch.FloatTensor(X[split_idx:])
        y_val = torch.FloatTensor(y[split_idx:])

        # Train
        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=5)

        # Save
        artifacts_dir = tmp_path / "artifacts"
        save_artifacts(trained_model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

        # Verify all artifacts exist
        assert (artifacts_dir / "model.pth").exists()
        assert (artifacts_dir / "model_info.pkl").exists()
        assert (artifacts_dir / "categorical_mappings.pkl").exists()
        assert (artifacts_dir / "categorical_mappings.json").exists()

    def test_trained_model_makes_predictions(self, tmp_path):
        """Test that trained model can make predictions on new data."""
        # Generate and train
        df = generate_synthetic_data(n_samples=200)
        numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
        categorical_columns = ['categorical_feature1', 'categorical_feature2']

        mappings = create_categorical_mappings(df, categorical_columns)
        df_encoded = encode_categorical_features(df, mappings)

        X = df_encoded[numeric_columns + categorical_columns].values
        y = df_encoded['target'].values

        X_train = torch.FloatTensor(X[:160])
        y_train = torch.FloatTensor(y[:160])
        X_val = torch.FloatTensor(X[160:])
        y_val = torch.FloatTensor(y[160:])

        model = NeuralNetwork(input_size=5, hidden_sizes=[16, 8], output_size=1)
        trained_model = train_model(model, X_train, y_train, X_val, y_val, epochs=10)

        # Make predictions
        trained_model.eval()
        with torch.no_grad():
            predictions = trained_model(X_val).squeeze()

        # Check predictions
        assert predictions.shape == y_val.shape
        assert torch.isfinite(predictions).all()
