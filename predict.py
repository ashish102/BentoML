import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
import json
import os
from typing import Dict, List

class NeuralNetwork(nn.Module):
    """
    Simple neural network for regression.
    """
    def __init__(self, input_size: int, hidden_sizes: List[int] = [64, 32], output_size: int = 1):
        super(NeuralNetwork, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)

def load_artifacts(artifacts_dir: str = 'artifacts'):
    """
    Load the model and categorical mappings from artifacts.
    """
    # Load model info
    model_info_path = os.path.join(artifacts_dir, 'model_info.pkl')
    with open(model_info_path, 'rb') as f:
        model_info = pickle.load(f)
    
    # Load categorical mappings
    mappings_path = os.path.join(artifacts_dir, 'categorical_mappings.pkl')
    with open(mappings_path, 'rb') as f:
        mappings = pickle.load(f)
    
    # Create and load model
    model = NeuralNetwork(input_size=model_info['input_size'], 
                         hidden_sizes=[64, 32], 
                         output_size=1)
    model_path = os.path.join(artifacts_dir, 'model.pth')
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    return model, mappings, model_info

def encode_categorical_features(df: pd.DataFrame, mappings: Dict) -> pd.DataFrame:
    """
    Encode categorical features using the provided mappings.
    """
    df_encoded = df.copy()
    for col, le in mappings.items():
        if col in df_encoded.columns:
            # Handle unseen categories
            try:
                # Try to transform the column
                df_encoded[col] = le.transform(df_encoded[col].astype(str))
            except ValueError:
                # If transformation fails (unseen categories), handle them
                known_classes = set(le.classes_)
                df_encoded[col] = df_encoded[col].apply(
                    lambda x: le.transform([str(x)])[0] if str(x) in known_classes else -1
                )
    return df_encoded

def predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    """
    Make predictions using the loaded model.
    """
    model.eval()
    with torch.no_grad():
        predictions = model(X).squeeze().detach().numpy()
    return predictions

def main():
    """
    Example prediction pipeline.
    """
    artifacts_dir = 'artifacts'
    
    if not os.path.exists(artifacts_dir):
        print(f"Error: Artifacts directory '{artifacts_dir}' not found. Please train the model first.")
        return
    
    # Load artifacts
    print("Loading artifacts...")
    model, mappings, model_info = load_artifacts(artifacts_dir)
    print(f"Model loaded with input size: {model_info['input_size']}")
    print(f"Numeric columns: {model_info['numeric_columns']}")
    print(f"Categorical columns: {model_info['categorical_columns']}")
    
    # Create sample data for prediction
    print("\nCreating sample data for prediction...")
    sample_data = pd.DataFrame({
        'numeric_feature1': [45.5, 55.2, 60.1],
        'numeric_feature2': [23.8, 26.5, 27.2],
        'numeric_feature3': [95.0, 105.5, 110.2],
        'categorical_feature1': ['A', 'B', 'C'],
        'categorical_feature2': ['X', 'Y', 'Z']
    })
    
    print("\nSample input data:")
    print(sample_data)
    
    # Encode categorical features
    sample_encoded = encode_categorical_features(sample_data, mappings)
    
    # Prepare features
    feature_columns = model_info['numeric_columns'] + model_info['categorical_columns']
    X = sample_encoded[feature_columns].values
    
    # Convert to tensor
    X_tensor = torch.FloatTensor(X)
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = predict(model, X_tensor)
    
    # Display results
    print("\nPredictions:")
    for i, pred in enumerate(predictions):
        print(f"Sample {i+1}: {pred:.4f}")
    
    print("\nPrediction completed successfully!")

if __name__ == '__main__':
    main()

