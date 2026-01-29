
import os
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from src.ml.lsm_model import MCDropoutLSM
from src.ml.evaluation import EvaluationHarness, DriftDetector

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

def load_data():
    """Load AqSolDB and select relevant features."""
    # Hardcoding path from previous step inspection
    data_path = "/Users/jonathanekowapprey/.cache/kagglehub/datasets/sorkun/aqsoldb-a-curated-aqueous-solubility-dataset/versions/1/curated-solubility-dataset.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    df = pd.read_csv(data_path)
    
    # Select features and target
    target_col = "Solubility"
    feature_cols = [
        "MolWt", "MolLogP", "MolMR", "HeavyAtomCount", 
        "NumHAcceptors", "NumHDonors", "NumRotatableBonds", 
        "NumValenceElectrons", "TPSA", "LabuteASA", 
        "BalabanJ", "BertzCT"
    ]
    
    # Filter for valid data
    df = df[feature_cols + [target_col]].dropna()
    
    return df, feature_cols, target_col

def train_and_evaluate():
    print("1. Loading AqSolDB dataset...")
    df, feature_cols, target_col = load_data()
    print(f"   Total samples available: {len(df)}")
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    # Scale features (important for Neural Networks)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Use proper train/test split (80% train, 20% test)
    print("\n2. Splitting Data (80% train, 20% test)...")
    n_train = int(len(df) * 0.8)
    print(f"   Training set size: {n_train} samples")
    print(f"   Test set size:     {len(df) - n_train} samples")
    
    # Split data
    indices = np.arange(len(df))
    np.random.shuffle(indices)
    
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    
    X_train, y_train = X_scaled[train_idx], y[train_idx]
    X_test, y_test = X_scaled[test_idx], y[test_idx]
    
    # Train Model with improved hyperparameters
    print("\n3. Training Limited Sample Model (MCDropoutLSM)...")
    print("   Architecture: [256, 128] | Epochs: 3000 | LR: 0.002 | Dropout: 0.05")
    model = MCDropoutLSM(
        input_dim=len(feature_cols),
        hidden_dims=[256, 128],  # Wider network
        output_dim=1,
        dropout_rate=0.05,  # Lower dropout for more capacity
        n_epochs=3000,  # More training
        learning_rate=0.002  # Balanced LR
    )
    
    metadata = model.train(X_train, y_train, feature_names=feature_cols)
    print(f"   Model Version: {metadata.version}")
    
    # Evaluate on Test Set
    print("\n4. Evaluating on held-out test set...")
    # Predicting on a subset of test set for speed in visualization
    viz_test_idx = test_idx[:100]
    X_test_viz, y_test_viz = X_scaled[viz_test_idx], y[viz_test_idx]
    
    result = model.predict(X_test_viz, confidence_level=0.95)
    
    # Calculate metrics
    mse = mean_squared_error(y_test_viz, result.mean)
    r2 = r2_score(y_test_viz, result.mean)
    
    print(f"   RMSE: {np.sqrt(mse):.4f}")
    print(f"   R2:   {r2:.4f}")
    
    # 5. Drift Detection Test
    print("\n5. Running Drift Detection...")
    detector = DriftDetector(threshold=2.0)
    detector.fit(X_train)
    
    # Method 1: Check test set (from same distribution, should be LOW drift)
    drift_result_test = detector.detect(X_test_viz)
    print(f"   Test Set Drift: {drift_result_test.drift_score:.4f} (Drifted: {drift_result_test.is_drifted})")
    
    # Method 2: Check OOD data (random noise)
    X_ood = np.random.randn(100, len(feature_cols)) * 5 + 5  # Shifted distribution
    drift_result_ood = detector.detect(X_ood)
    print(f"   OOD Data Drift: {drift_result_ood.drift_score:.4f} (Drifted: {drift_result_ood.is_drifted})")

    # 6. Visualization
    print("\n6. Generating Visualization (results.png)...")
    plt.figure(figsize=(12, 6))
    
    # Sort by actual value for cleaner plot
    sort_idx = np.argsort(y_test_viz)
    y_sorted = y_test_viz[sort_idx]
    pred_sorted = result.mean[sort_idx]
    ci_lower_sorted = result.confidence_interval_lower[sort_idx]
    ci_upper_sorted = result.confidence_interval_upper[sort_idx]
    
    # Plot Actual vs Predicted with Uncertainty
    plt.plot(y_sorted, label="Actual Solubility", color="black", linewidth=2)
    plt.plot(pred_sorted, label="Predicted Mean", color="blue", linewidth=1, alpha=0.8)
    plt.fill_between(
        range(len(y_sorted)), 
        ci_lower_sorted, 
        ci_upper_sorted, 
        color="blue", 
        alpha=0.2, 
        label="95% Confidence Interval"
    )
    
    plt.title(f"LSM Performance (Trained on ONLY {n_train} samples)\nRMSE: {np.sqrt(mse):.3f}")
    plt.xlabel("Test Samples (Sorted by Solubility)")
    plt.ylabel("Aqueous Solubility (LogS)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("aqsol_results.png")
    print("   Saved plot to 'aqsol_results.png'")

if __name__ == "__main__":
    train_and_evaluate()
