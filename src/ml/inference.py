"""
Inference Pipeline for SWAP

Safe model loading, prediction, and caching for low-latency inference.
"""

import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from src.audit.logger import AuditLogger
from src.config import get_settings
from src.ml.lsm_model import MCDropoutLSM, ModelRegistry, PredictionResult

logger = structlog.get_logger(__name__)


class InferenceService:
    """
    High-level inference service for LSM predictions.

    Provides:
    - Safe model loading with fallbacks
    - Caching for repeated predictions
    - Structured audit logging
    - Latency tracking
    """

    def __init__(self, registry: ModelRegistry | None = None):
        settings = get_settings()
        self.registry = registry or ModelRegistry(Path(settings.model_cache_dir))
        self._default_model: MCDropoutLSM | None = None
        self._default_version: str | None = None

    def _get_or_create_default_model(self) -> tuple[MCDropoutLSM, str]:
        """Get or create a default model for demonstration."""
        if self._default_model is None:
            # Create a simple default model
            self._default_model = MCDropoutLSM(
                input_dim=5,
                hidden_dims=[16, 8],
                output_dim=1,
                n_mc_samples=50,
            )

            # Train on synthetic data for demo
            np.random.seed(42)
            X_train = np.random.randn(30, 5)
            y_train = X_train[:, 0] * 0.5 + X_train[:, 1] * 0.3 + np.random.randn(30) * 0.1

            self._default_model.train(X_train, y_train)
            self._default_version = self._default_model.get_version()

            logger.info(
                "Created default model",
                version=self._default_version,
            )

        return self._default_model, self._default_version or "unknown"

    def predict(
        self,
        features: dict[str, float | list[float]],
        model_version: str | None = None,
        return_uncertainty: bool = True,
    ) -> dict[str, Any]:
        """
        Run inference with uncertainty quantification.

        Args:
            features: Dictionary of feature names to values
            model_version: Specific model version to use (optional)
            return_uncertainty: Whether to include uncertainty estimates

        Returns:
            Dictionary with prediction, uncertainty, and metadata
        """
        start_time = time.perf_counter()

        try:
            # Get model
            if model_version:
                model = self.registry.get(model_version)
                version = model_version
            else:
                model, version = self._get_or_create_default_model()

            # Convert features to array
            X = self._features_to_array(features)

            # Run prediction
            result: PredictionResult = model.predict(X)

            inference_time_ms = (time.perf_counter() - start_time) * 1000

            response = {
                "prediction": float(result.mean) if result.mean.ndim == 0 else result.mean.tolist(),
                "model_version": version,
                "inference_time_ms": round(inference_time_ms, 2),
            }

            if return_uncertainty:
                response["uncertainty"] = {
                    "std": float(result.std) if result.std.ndim == 0 else result.std.tolist(),
                    "confidence_interval": {
                        "lower": float(result.confidence_interval_lower)
                        if result.confidence_interval_lower.ndim == 0
                        else result.confidence_interval_lower.tolist(),
                        "upper": float(result.confidence_interval_upper)
                        if result.confidence_interval_upper.ndim == 0
                        else result.confidence_interval_upper.tolist(),
                        "level": result.confidence_level,
                    },
                }

            # Compute audit hash
            response["audit_hash"] = AuditLogger.compute_hash({
                "input": features,
                "output": response["prediction"],
                "model_version": version,
            })

            logger.info(
                "Inference completed",
                model_version=version,
                inference_time_ms=response["inference_time_ms"],
            )

            return response

        except Exception as e:
            logger.error("Inference failed", error=str(e))
            raise

    def _features_to_array(self, features: dict[str, float | list[float]]) -> np.ndarray:
        """Convert feature dictionary to numpy array."""
        values = []
        for key in sorted(features.keys()):
            val = features[key]
            if isinstance(val, list):
                values.extend(val)
            else:
                values.append(val)
        return np.array([values], dtype=np.float32)


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    """Get cached inference service instance."""
    return InferenceService()
