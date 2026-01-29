"""
Evaluation Harness for Limited Sample Models

Testing utilities for validating model performance on small datasets,
including cross-validation, calibration checks, and drift detection.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import KFold

from src.ml.lsm_model import AbstractLSM, MCDropoutLSM, PredictionResult


@dataclass
class EvaluationMetrics:
    """Metrics from model evaluation."""

    rmse: float
    mae: float
    r2: float
    calibration_error: float  # How well uncertainty matches actual errors
    coverage_95: float  # Fraction of true values in 95% CI
    mean_interval_width: float


@dataclass
class DriftResult:
    """Result of drift detection analysis."""

    is_drifted: bool
    drift_score: float
    reference_mean: float
    reference_std: float
    current_mean: float
    current_std: float
    threshold: float


class EvaluationHarness:
    """
    Testing suite for validating LSM performance.

    Designed for small datasets where traditional train/test splits
    may not be reliable. Uses k-fold cross-validation and
    calibration metrics.
    """

    def __init__(self, model_class: type[AbstractLSM] = MCDropoutLSM, n_folds: int = 5):
        self.model_class = model_class
        self.n_folds = n_folds

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_kwargs: dict[str, Any] | None = None,
    ) -> EvaluationMetrics:
        """
        Run k-fold cross-validation with calibration metrics.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target values (n_samples,)
            model_kwargs: Arguments for model instantiation

        Returns:
            EvaluationMetrics with RMSE, calibration error, coverage, etc.
        """
        model_kwargs = model_kwargs or {}
        model_kwargs.setdefault("input_dim", X.shape[1])

        kf = KFold(n_splits=min(self.n_folds, len(X)), shuffle=True, random_state=42)

        all_predictions = []
        all_stds = []
        all_ci_lower = []
        all_ci_upper = []
        all_true = []

        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Train model
            model = self.model_class(**model_kwargs)
            model.train(X_train, y_train)

            # Predict
            result: PredictionResult = model.predict(X_test)

            all_predictions.extend(result.mean.flatten().tolist())
            all_stds.extend(result.std.flatten().tolist())
            all_ci_lower.extend(result.confidence_interval_lower.flatten().tolist())
            all_ci_upper.extend(result.confidence_interval_upper.flatten().tolist())
            all_true.extend(y_test.flatten().tolist())

        predictions = np.array(all_predictions)
        stds = np.array(all_stds)
        ci_lower = np.array(all_ci_lower)
        ci_upper = np.array(all_ci_upper)
        true_values = np.array(all_true)

        # Compute metrics
        errors = predictions - true_values
        rmse = np.sqrt(np.mean(errors**2))
        mae = np.mean(np.abs(errors))

        # R²
        ss_res = np.sum(errors**2)
        ss_tot = np.sum((true_values - np.mean(true_values))**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Calibration: Compare predicted std to actual errors
        normalized_errors = np.abs(errors) / (stds + 1e-8)
        # Perfect calibration: 68% of errors should be within 1 std
        within_1_std = np.mean(normalized_errors < 1)
        calibration_error = abs(within_1_std - 0.68)

        # Coverage: Fraction of true values within 95% CI
        in_interval = (true_values >= ci_lower) & (true_values <= ci_upper)
        coverage_95 = np.mean(in_interval)

        # Mean interval width
        mean_interval_width = np.mean(ci_upper - ci_lower)

        return EvaluationMetrics(
            rmse=float(rmse),
            mae=float(mae),
            r2=float(r2),
            calibration_error=float(calibration_error),
            coverage_95=float(coverage_95),
            mean_interval_width=float(mean_interval_width),
        )


class DriftDetector:
    """
    Detect distribution shift between training and inference data.

    Uses statistical tests to identify when the input distribution
    has changed significantly from the training distribution.
    """

    def __init__(self, threshold: float = 2.0):
        """
        Args:
            threshold: Number of standard deviations to consider drift
        """
        self.threshold = threshold
        self._reference_stats: dict[str, tuple[float, float]] | None = None

    def fit(self, X: np.ndarray) -> None:
        """
        Compute reference statistics from training data.

        Args:
            X: Training feature matrix (n_samples, n_features)
        """
        self._reference_stats = {}
        for i in range(X.shape[1]):
            self._reference_stats[f"feature_{i}"] = (
                float(np.mean(X[:, i])),
                float(np.std(X[:, i])),
            )

    def detect(self, X: np.ndarray) -> DriftResult:
        """
        Check if new data shows distribution drift.

        Args:
            X: New feature matrix to check

        Returns:
            DriftResult with drift status and statistics
        """
        if self._reference_stats is None:
            raise ValueError("Must call fit() before detect()")

        drift_scores = []

        for i in range(X.shape[1]):
            key = f"feature_{i}"
            if key not in self._reference_stats:
                continue

            ref_mean, ref_std = self._reference_stats[key]
            current_mean = float(np.mean(X[:, i]))
            current_std = float(np.std(X[:, i]))

            # Z-score of the difference in means
            if ref_std > 0:
                z_score = abs(current_mean - ref_mean) / ref_std
                drift_scores.append(z_score)

        if not drift_scores:
            return DriftResult(
                is_drifted=False,
                drift_score=0.0,
                reference_mean=0.0,
                reference_std=0.0,
                current_mean=0.0,
                current_std=0.0,
                threshold=self.threshold,
            )

        max_drift = max(drift_scores)
        avg_drift = np.mean(drift_scores)

        # Get overall statistics
        ref_mean = np.mean([v[0] for v in self._reference_stats.values()])
        ref_std = np.mean([v[1] for v in self._reference_stats.values()])
        current_mean = float(np.mean(X))
        current_std = float(np.std(X))

        return DriftResult(
            is_drifted=max_drift > self.threshold,
            drift_score=float(avg_drift),
            reference_mean=float(ref_mean),
            reference_std=float(ref_std),
            current_mean=current_mean,
            current_std=current_std,
            threshold=self.threshold,
        )
