import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate synthetic data with numeric and categorical features.
    """
    # Numeric features
    feature1 = np.random.randn(n_samples) * 10 + 50  # Mean 50, std 10
    feature2 = np.random.randn(n_samples) * 5 + 25   # Mean 25, std 5
    feature3 = np.random.randn(n_samples) * 15 + 100 # Mean 100, std 15
    
    # Categorical features
    categories = ['A', 'B', 'C', 'D']
    category1 = np.random.choice(categories, n_samples)
    
    categories2 = ['X', 'Y', 'Z']
    category2 = np.random.choice(categories2, n_samples)
    
    # Target variable (regression target, influenced by all features)
    target = (feature1 * 0.5 + 
              feature2 * 0.3 + 
              feature3 * 0.2 + 
              np.random.randn(n_samples) * 2 +  # Add some noise
              np.where(category1 == 'A', 10, 
                      np.where(category1 == 'B', 5, 
                              np.where(category1 == 'C', 0, -5))) +
              np.where(category2 == 'X', 5,
                      np.where(category2 == 'Y', 0, -5)))
    
    # Create DataFrame
    df = pd.DataFrame({
        'numeric_feature1': feature1,
        'numeric_feature2': feature2,
        'numeric_feature3': feature3,
        'categorical_feature1': category1,
        'categorical_feature2': category2,
        'target': target
    })
    
    return df

def create_categorical_mappings(df: pd.DataFrame, categorical_columns: List[str]) -> Dict[str, LabelEncoder]:
    """
    Create label encoders for categorical features and return mappings.
    """
    mappings = {}
    for col in categorical_columns:
        le = LabelEncoder()
        le.fit(df[col])
        mappings[col] = le
    return mappings

def encode_categorical_features(df: pd.DataFrame, mappings: Dict[str, LabelEncoder]) -> pd.DataFrame:
    """
    Encode categorical features using the provided mappings.
    """
    df_encoded = df.copy()
    for col, le in mappings.items():
        df_encoded[col] = le.transform(df[col])
    return df_encoded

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

def train_model(model: nn.Module, X_train: torch.Tensor, y_train: torch.Tensor, 
                X_val: torch.Tensor, y_val: torch.Tensor, epochs: int = 100, 
                batch_size: int = 32, learning_rate: float = 0.001):
    """
    Train the neural network model.
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X).squeeze()
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_predictions = model(X_val).squeeze()
            val_loss = criterion(val_predictions, y_val).item()
        
        train_loss /= len(train_loader)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch+1}')
            break
    
    return model

def save_artifacts(model: nn.Module, mappings: Dict[str, LabelEncoder], 
                  numeric_columns: List[str], categorical_columns: List[str],
                  artifacts_dir: str = 'artifacts'):
    """
    Save the model and categorical mappings as artifacts.
    """
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Save PyTorch model
    model_path = os.path.join(artifacts_dir, 'model.pth')
    torch.save(model.state_dict(), model_path)
    print(f'Model saved to {model_path}')
    
    # Save model architecture info
    model_info = {
        'input_size': len(numeric_columns) + len(categorical_columns),
        'numeric_columns': numeric_columns,
        'categorical_columns': categorical_columns
    }
    model_info_path = os.path.join(artifacts_dir, 'model_info.pkl')
    with open(model_info_path, 'wb') as f:
        pickle.dump(model_info, f)
    print(f'Model info saved to {model_info_path}')
    
    # Save categorical mappings
    mappings_path = os.path.join(artifacts_dir, 'categorical_mappings.pkl')
    with open(mappings_path, 'wb') as f:
        pickle.dump(mappings, f)
    print(f'Categorical mappings saved to {mappings_path}')
    
    # Save mapping details as JSON for readability
    import json
    mappings_dict = {}
    for col, le in mappings.items():
        mappings_dict[col] = {
            'classes': le.classes_.tolist(),
            'mapping': {cls: int(idx) for idx, cls in enumerate(le.classes_)}
        }
    
    mappings_json_path = os.path.join(artifacts_dir, 'categorical_mappings.json')
    with open(mappings_json_path, 'w') as f:
        json.dump(mappings_dict, f, indent=2)
    print(f'Categorical mappings (JSON) saved to {mappings_json_path}')

def main():
    """
    Main training pipeline.
    """
    print("Generating synthetic data...")
    df = generate_synthetic_data(n_samples=1000)
    print(f"Generated {len(df)} samples")
    print(f"\nData preview:")
    print(df.head())
    print(f"\nData info:")
    print(df.info())
    
    # Define columns
    numeric_columns = ['numeric_feature1', 'numeric_feature2', 'numeric_feature3']
    categorical_columns = ['categorical_feature1', 'categorical_feature2']
    
    # Create categorical mappings
    print("\nCreating categorical mappings...")
    mappings = create_categorical_mappings(df, categorical_columns)
    for col, le in mappings.items():
        print(f"{col}: {dict(zip(le.classes_, range(len(le.classes_))))}")
    
    # Encode categorical features
    print("\nEncoding categorical features...")
    df_encoded = encode_categorical_features(df, mappings)
    
    # Prepare features (only numeric after encoding)
    X = df_encoded[numeric_columns + categorical_columns].values
    y = df_encoded['target'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train)
    X_val = torch.FloatTensor(X_val)
    X_test = torch.FloatTensor(X_test)
    y_train = torch.FloatTensor(y_train)
    y_val = torch.FloatTensor(y_val)
    y_test = torch.FloatTensor(y_test)
    
    print(f"\nData split:")
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Input size: {X_train.shape[1]}")
    
    # Create model
    print("\nCreating neural network model...")
    model = NeuralNetwork(input_size=X_train.shape[1], hidden_sizes=[64, 32], output_size=1)
    print(model)
    
    # Train model
    print("\nTraining model...")
    model = train_model(model, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, learning_rate=0.001)
    
    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_predictions = model(X_test).squeeze()
        test_loss = nn.MSELoss()(test_predictions, y_test).item()
        test_mae = nn.L1Loss()(test_predictions, y_test).item()
    
    print(f"\nTest Results:")
    print(f"MSE: {test_loss:.4f}")
    print(f"MAE: {test_mae:.4f}")
    
    # Save artifacts
    print("\nSaving artifacts...")
    save_artifacts(model, mappings, numeric_columns, categorical_columns)
    
    print("\nTraining completed successfully!")

if __name__ == '__main__':
    main()

