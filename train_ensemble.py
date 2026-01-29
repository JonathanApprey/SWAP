"""
Ensemble Training for AqSolDB with Multiple LSM Models
Combines predictions from 5 models with different random seeds for improved accuracy.
"""

import os
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from src.ml.lsm_model import MCDropoutLSM

def load_data():
    """Load AqSolDB and select relevant features."""
    data_path = "/Users/jonathanekowapprey/.cache/kagglehub/datasets/sorkun/aqsoldb-a-curated-aqueous-solubility-dataset/versions/1/curated-solubility-dataset.csv"
    df = pd.read_csv(data_path)
    
    target_col = "Solubility"
    feature_cols = [
        "MolWt", "MolLogP", "MolMR", "HeavyAtomCount", 
        "NumHAcceptors", "NumHDonors", "NumRotatableBonds", 
        "NumValenceElectrons", "TPSA", "LabuteASA", 
        "BalabanJ", "BertzCT"
    ]
    
    df = df[feature_cols + [target_col]].dropna()
    return df, feature_cols, target_col


def train_ensemble():
    print("=" * 60)
    print("ENSEMBLE TRAINING: 5 LSM Models")
    print("=" * 60)
    
    print("\n1. Loading AqSolDB dataset...")
    df, feature_cols, target_col = load_data()
    print(f"   Total samples: {len(df)}")
    
    X = df[feature_cols].values
    y = df[target_col].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fixed train/test split
    np.random.seed(42)
    n_train = int(len(df) * 0.8)
    indices = np.arange(len(df))
    np.random.shuffle(indices)
    
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    
    X_train, y_train = X_scaled[train_idx], y[train_idx]
    X_test, y_test = X_scaled[test_idx], y[test_idx]
    
    print(f"   Train: {len(train_idx)} | Test: {len(test_idx)}")
    
    # Train ensemble of models with different seeds
    n_models = 5
    models = []
    individual_predictions = []
    
    print(f"\n2. Training {n_models} models with different seeds...")
    
    for i in range(n_models):
        seed = 42 + i * 17  # Different seed for each model
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        print(f"\n   Model {i+1}/{n_models} (seed={seed})...")
        
        model = MCDropoutLSM(
            input_dim=len(feature_cols),
            hidden_dims=[256, 128],
            output_dim=1,
            dropout_rate=0.05,
            n_epochs=2000,  # Slightly fewer epochs since we have 5 models
            learning_rate=0.002
        )
        
        model.train(X_train, y_train, feature_names=feature_cols)
        models.append(model)
        
        # Get predictions on test set
        result = model.predict(X_test, confidence_level=0.95)
        individual_predictions.append(result.mean)
        
        # Individual model performance
        rmse = np.sqrt(mean_squared_error(y_test, result.mean))
        r2 = r2_score(y_test, result.mean)
        print(f"      RMSE: {rmse:.4f} | R²: {r2:.4f}")
    
    # Ensemble prediction (average of all models)
    print("\n3. Computing Ensemble Predictions...")
    ensemble_predictions = np.mean(individual_predictions, axis=0)
    ensemble_std = np.std(individual_predictions, axis=0)  # Uncertainty from disagreement
    
    ensemble_rmse = np.sqrt(mean_squared_error(y_test, ensemble_predictions))
    ensemble_r2 = r2_score(y_test, ensemble_predictions)
    
    print(f"\n" + "=" * 60)
    print(f"ENSEMBLE RESULTS:")
    print(f"   RMSE: {ensemble_rmse:.4f}")
    print(f"   R²:   {ensemble_r2:.4f}")
    print("=" * 60)
    
    # Visualization
    print("\n4. Generating Visualization...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Predicted vs Actual
    ax1 = axes[0]
    ax1.scatter(y_test, ensemble_predictions, alpha=0.3, s=10, c='blue')
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect')
    ax1.set_xlabel('Actual Solubility (LogS)')
    ax1.set_ylabel('Predicted Solubility (LogS)')
    ax1.set_title(f'Ensemble Model: Predicted vs Actual\nR² = {ensemble_r2:.3f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Residuals with uncertainty
    ax2 = axes[1]
    residuals = y_test - ensemble_predictions
    ax2.scatter(ensemble_predictions, residuals, alpha=0.3, s=10, c='green')
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.fill_between(
        [ensemble_predictions.min(), ensemble_predictions.max()],
        [-ensemble_std.mean()*2, -ensemble_std.mean()*2],
        [ensemble_std.mean()*2, ensemble_std.mean()*2],
        alpha=0.2, color='orange', label='±2σ (Ensemble Uncertainty)'
    )
    ax2.set_xlabel('Predicted Solubility (LogS)')
    ax2.set_ylabel('Residual (Actual - Predicted)')
    ax2.set_title('Residual Plot')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ensemble_results.png', dpi=150)
    print("   Saved to 'ensemble_results.png'")
    
    return ensemble_r2, ensemble_rmse


if __name__ == "__main__":
    train_ensemble()
