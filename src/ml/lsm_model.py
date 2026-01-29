"""
Limited Sample Model (LSM) Implementation

Core ML module designed for high-stakes environments where:
- Data is scarce (<50 samples)
- Accuracy is critical
- Uncertainty quantification is required
- Systems must be audit-ready

This implementation uses a Bayesian approach with Gaussian Processes
for principled uncertainty estimation.
"""

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ModelMetadata:
    """Metadata for model versioning and traceability."""

    version: str
    architecture: str
    config_hash: str
    trained_at: str | None
    training_samples: int
    input_features: list[str]


@dataclass
class PredictionResult:
    """Result of model prediction with uncertainty."""

    mean: np.ndarray
    std: np.ndarray
    confidence_interval_lower: np.ndarray
    confidence_interval_upper: np.ndarray
    confidence_level: float = 0.95

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "confidence_interval_lower": self.confidence_interval_lower.tolist(),
            "confidence_interval_upper": self.confidence_interval_upper.tolist(),
            "confidence_level": self.confidence_level,
        }


class AbstractLSM(ABC):
    """
    Abstract base class for Limited Sample Models.

    All LSM implementations must provide:
    1. Training on small datasets
    2. Prediction with uncertainty quantification
    3. Model versioning for audit trails
    """

    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray) -> ModelMetadata:
        """
        Train the model on a small dataset.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Target values of shape (n_samples,) or (n_samples, n_outputs)

        Returns:
            ModelMetadata with version and config information
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> PredictionResult:
        """
        Make predictions with uncertainty quantification.

        Args:
            X: Feature matrix of shape (n_samples, n_features)

        Returns:
            PredictionResult with mean, std, and confidence intervals
        """
        pass

    @abstractmethod
    def get_version(self) -> str:
        """Get the current model version (hash of weights + config)."""
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save model to disk."""
        pass

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load model from disk."""
        pass


class BayesianNeuralNetwork(nn.Module):
    """
    A simple Bayesian Neural Network using MC Dropout.

    Uses dropout during inference to approximate Bayesian inference,
    providing uncertainty estimates without the computational cost
    of full variational inference.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] = [32, 16],
        output_dim: int = 1,
        dropout_rate: float = 0.2,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class MCDropoutLSM(AbstractLSM):
    """
    Limited Sample Model using MC Dropout for uncertainty.

    Designed for scenarios with:
    - 10-100 training samples
    - Need for calibrated uncertainty
    - Tabular or low-dimensional data

    The model uses multiple forward passes with dropout at inference
    time to estimate prediction uncertainty.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] = [32, 16],
        output_dim: int = 1,
        dropout_rate: float = 0.2,
        n_mc_samples: int = 100,
        learning_rate: float = 0.01,
        n_epochs: int = 200,
        device: str | None = None,
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        self.n_mc_samples = n_mc_samples
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = BayesianNeuralNetwork(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout_rate=dropout_rate,
        ).to(self.device)

        self._version: str | None = None
        self._metadata: ModelMetadata | None = None
        self._input_features: list[str] = []

    def _compute_version(self) -> str:
        """Compute a hash of model weights + config."""
        state_dict = self.model.state_dict()
        config = {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "output_dim": self.output_dim,
            "dropout_rate": self.dropout_rate,
        }

        # Hash weights
        weight_bytes = b""
        for key in sorted(state_dict.keys()):
            weight_bytes += state_dict[key].cpu().numpy().tobytes()

        # Combine with config
        config_bytes = json.dumps(config, sort_keys=True).encode()
        combined = weight_bytes + config_bytes

        return hashlib.sha256(combined).hexdigest()[:16]

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> ModelMetadata:
        """
        Train the model using standard SGD with early stopping.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target values (n_samples,) or (n_samples, n_outputs)
            feature_names: Optional names for features

        Returns:
            ModelMetadata for audit trail
        """
        from datetime import datetime, timezone

        # Convert to tensors
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y, dtype=torch.float32).to(self.device)

        if y_tensor.dim() == 1:
            y_tensor = y_tensor.unsqueeze(-1)

        # Store feature names
        self._input_features = feature_names or [f"feature_{i}" for i in range(X.shape[1])]

        # Setup optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        # Training loop
        self.model.train()
        best_loss = float("inf")
        patience = 20
        patience_counter = 0

        for epoch in range(self.n_epochs):
            optimizer.zero_grad()
            predictions = self.model(X_tensor)
            loss = criterion(predictions, y_tensor)
            loss.backward()
            optimizer.step()

            # Early stopping
            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # Compute version
        self._version = self._compute_version()

        # Create metadata
        config = {
            "hidden_dims": self.hidden_dims,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
        }
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]

        self._metadata = ModelMetadata(
            version=self._version,
            architecture="MCDropoutLSM",
            config_hash=config_hash,
            trained_at=datetime.now(timezone.utc).isoformat(),
            training_samples=len(X),
            input_features=self._input_features,
        )

        return self._metadata

    def predict(self, X: np.ndarray, confidence_level: float = 0.95) -> PredictionResult:
        """
        Make predictions with MC Dropout uncertainty estimation.

        Performs multiple forward passes with dropout enabled
        to approximate the posterior predictive distribution.

        Args:
            X: Feature matrix (n_samples, n_features)
            confidence_level: Confidence level for intervals (default 0.95)

        Returns:
            PredictionResult with mean, std, and confidence intervals
        """
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        # Enable dropout during inference
        self.model.train()

        # Collect MC samples
        predictions = []
        with torch.no_grad():
            for _ in range(self.n_mc_samples):
                pred = self.model(X_tensor)
                predictions.append(pred.cpu().numpy())

        predictions = np.array(predictions)  # Shape: (n_mc_samples, n_samples, n_outputs)

        # Compute statistics
        mean = predictions.mean(axis=0).squeeze()
        std = predictions.std(axis=0).squeeze()

        # Compute confidence intervals
        alpha = 1 - confidence_level
        lower_percentile = alpha / 2 * 100
        upper_percentile = (1 - alpha / 2) * 100

        ci_lower = np.percentile(predictions, lower_percentile, axis=0).squeeze()
        ci_upper = np.percentile(predictions, upper_percentile, axis=0).squeeze()

        return PredictionResult(
            mean=mean,
            std=std,
            confidence_interval_lower=ci_lower,
            confidence_interval_upper=ci_upper,
            confidence_level=confidence_level,
        )

    def get_version(self) -> str:
        """Get current model version hash."""
        if self._version is None:
            self._version = self._compute_version()
        return self._version

    def save(self, path: Path) -> None:
        """Save model weights and metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": {
                "input_dim": self.input_dim,
                "hidden_dims": self.hidden_dims,
                "output_dim": self.output_dim,
                "dropout_rate": self.dropout_rate,
                "n_mc_samples": self.n_mc_samples,
            },
            "version": self._version,
            "metadata": self._metadata,
        }, path)

    def load(self, path: Path) -> None:
        """Load model weights and metadata."""
        checkpoint = torch.load(path, map_location=self.device)

        # Restore config
        config = checkpoint["config"]
        self.input_dim = config["input_dim"]
        self.hidden_dims = config["hidden_dims"]
        self.output_dim = config["output_dim"]
        self.dropout_rate = config["dropout_rate"]
        self.n_mc_samples = config["n_mc_samples"]

        # Recreate model with correct architecture
        self.model = BayesianNeuralNetwork(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            output_dim=self.output_dim,
            dropout_rate=self.dropout_rate,
        ).to(self.device)

        # Load weights
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self._version = checkpoint["version"]
        self._metadata = checkpoint["metadata"]


class ModelRegistry:
    """
    Registry for managing and versioning LSM models.

    Provides:
    - Model loading/saving with version tracking
    - Lookup by version hash
    - Audit trail for which model produced which prediction
    """

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, AbstractLSM] = {}

    def register(self, model: AbstractLSM, name: str) -> str:
        """
        Register and save a trained model.

        Args:
            model: The trained LSM model
            name: Base name for the model

        Returns:
            The full version identifier
        """
        version = model.get_version()
        filename = f"{name}_{version}.pt"
        path = self.models_dir / filename

        model.save(path)
        self._cache[version] = model

        return version

    def get(self, version: str, model_class: type[AbstractLSM] = MCDropoutLSM) -> AbstractLSM:
        """
        Get a model by version.

        Args:
            version: The version hash
            model_class: The class to instantiate

        Returns:
            The loaded model
        """
        if version in self._cache:
            return self._cache[version]

        # Find model file
        for path in self.models_dir.glob(f"*_{version}.pt"):
            model = model_class(input_dim=1)  # Will be overwritten by load
            model.load(path)
            self._cache[version] = model
            return model

        raise ValueError(f"Model version {version} not found")

    def list_versions(self) -> list[str]:
        """List all registered model versions."""
        versions = []
        for path in self.models_dir.glob("*.pt"):
            # Extract version from filename
            parts = path.stem.rsplit("_", 1)
            if len(parts) == 2:
                versions.append(parts[1])
        return versions
