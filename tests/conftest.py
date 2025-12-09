"""
Pytest configuration and shared fixtures for BentoML tests.
"""
import pytest
import torch
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from sklearn.preprocessing import LabelEncoder
import pickle

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)


@pytest.fixture
def sample_numeric_data():
    """Generate sample numeric data for testing."""
    return pd.DataFrame({
        'numeric_feature1': [45.5, 55.2, 60.1],
        'numeric_feature2': [23.8, 26.5, 27.2],
        'numeric_feature3': [95.0, 105.5, 110.2]
    })


@pytest.fixture
def sample_categorical_data():
    """Generate sample categorical data for testing."""
    return pd.DataFrame({
        'categorical_feature1': ['A', 'B', 'C'],
        'categorical_feature2': ['X', 'Y', 'Z']
    })


@pytest.fixture
def sample_full_data(sample_numeric_data, sample_categorical_data):
    """Generate complete sample data with numeric and categorical features."""
    return pd.concat([sample_numeric_data, sample_categorical_data], axis=1)


@pytest.fixture
def sample_synthetic_data():
    """Generate larger synthetic dataset for training tests."""
    n_samples = 100

    # Numeric features
    feature1 = np.random.randn(n_samples) * 10 + 50
    feature2 = np.random.randn(n_samples) * 5 + 25
    feature3 = np.random.randn(n_samples) * 15 + 100

    # Categorical features
    categories = ['A', 'B', 'C', 'D']
    category1 = np.random.choice(categories, n_samples)

    categories2 = ['X', 'Y', 'Z']
    category2 = np.random.choice(categories2, n_samples)

    # Target variable
    target = (feature1 * 0.5 +
              feature2 * 0.3 +
              feature3 * 0.2 +
              np.random.randn(n_samples) * 2)

    return pd.DataFrame({
        'numeric_feature1': feature1,
        'numeric_feature2': feature2,
        'numeric_feature3': feature3,
        'categorical_feature1': category1,
        'categorical_feature2': category2,
        'target': target
    })


@pytest.fixture
def categorical_mappings():
    """Create sample categorical mappings (label encoders)."""
    mappings = {}

    # Create encoder for categorical_feature1
    le1 = LabelEncoder()
    le1.fit(['A', 'B', 'C', 'D'])
    mappings['categorical_feature1'] = le1

    # Create encoder for categorical_feature2
    le2 = LabelEncoder()
    le2.fit(['X', 'Y', 'Z'])
    mappings['categorical_feature2'] = le2

    return mappings


@pytest.fixture
def simple_neural_network():
    """Create a simple neural network for testing."""
    from predict import NeuralNetwork
    model = NeuralNetwork(input_size=5, hidden_sizes=[8, 4], output_size=1)
    return model


@pytest.fixture
def temp_artifacts_dir(tmp_path, simple_neural_network, categorical_mappings):
    """Create a temporary artifacts directory with model files."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()

    # Save model
    model_path = artifacts_dir / "model.pth"
    torch.save(simple_neural_network.state_dict(), model_path)

    # Save model info
    model_info = {
        'input_size': 5,
        'numeric_columns': ['numeric_feature1', 'numeric_feature2', 'numeric_feature3'],
        'categorical_columns': ['categorical_feature1', 'categorical_feature2']
    }
    model_info_path = artifacts_dir / "model_info.pkl"
    with open(model_info_path, 'wb') as f:
        pickle.dump(model_info, f)

    # Save categorical mappings
    mappings_path = artifacts_dir / "categorical_mappings.pkl"
    with open(mappings_path, 'wb') as f:
        pickle.dump(categorical_mappings, f)

    # Save mappings as JSON
    import json
    mappings_dict = {}
    for col, le in categorical_mappings.items():
        mappings_dict[col] = {
            'classes': le.classes_.tolist(),
            'mapping': {cls: int(idx) for idx, cls in enumerate(le.classes_)}
        }

    mappings_json_path = artifacts_dir / "categorical_mappings.json"
    with open(mappings_json_path, 'w') as f:
        json.dump(mappings_dict, f, indent=2)

    yield str(artifacts_dir)

    # Cleanup is handled automatically by tmp_path


@pytest.fixture
def sample_prediction_input():
    """Create sample input for predictions."""
    return {
        'numeric_feature1': 50.0,
        'numeric_feature2': 25.0,
        'numeric_feature3': 100.0,
        'categorical_feature1': 'A',
        'categorical_feature2': 'X'
    }


@pytest.fixture
def batch_prediction_input():
    """Create batch input for predictions."""
    return [
        {
            'numeric_feature1': 45.5,
            'numeric_feature2': 23.8,
            'numeric_feature3': 95.0,
            'categorical_feature1': 'A',
            'categorical_feature2': 'X'
        },
        {
            'numeric_feature1': 55.2,
            'numeric_feature2': 26.5,
            'numeric_feature3': 105.5,
            'categorical_feature1': 'B',
            'categorical_feature2': 'Y'
        },
        {
            'numeric_feature1': 60.1,
            'numeric_feature2': 27.2,
            'numeric_feature3': 110.2,
            'categorical_feature1': 'C',
            'categorical_feature2': 'Z'
        }
    ]


@pytest.fixture
def trained_model_artifacts(tmp_path):
    """
    Create a fully trained model with all artifacts.
    This fixture runs the training pipeline and saves artifacts.
    """
    from train_model import (
        generate_synthetic_data,
        create_categorical_mappings,
        encode_categorical_features,
        NeuralNetwork,
        train_model,
        save_artifacts
    )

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

    # Simple train/val split
    split_idx = int(0.8 * len(X))
    X_train = torch.FloatTensor(X[:split_idx])
    y_train = torch.FloatTensor(y[:split_idx])
    X_val = torch.FloatTensor(X[split_idx:])
    y_val = torch.FloatTensor(y[split_idx:])

    # Train model
    model = NeuralNetwork(input_size=5, hidden_sizes=[64, 32], output_size=1)
    model = train_model(model, X_train, y_train, X_val, y_val, epochs=10, batch_size=16)

    # Save artifacts
    artifacts_dir = tmp_path / "trained_artifacts"
    save_artifacts(model, mappings, numeric_columns, categorical_columns, str(artifacts_dir))

    yield str(artifacts_dir)


@pytest.fixture
def mock_service_environment(monkeypatch, temp_artifacts_dir):
    """Set up environment for service testing."""
    # Create a base artifacts directory with model subdirectory
    base_dir = os.path.dirname(temp_artifacts_dir)
    artifacts_base = os.path.join(base_dir, "artifacts")
    os.makedirs(artifacts_base, exist_ok=True)

    # Create a model subdirectory
    model_dir = os.path.join(artifacts_base, "model_v1")
    shutil.copytree(temp_artifacts_dir, model_dir)

    yield artifacts_base, "model_v1"
