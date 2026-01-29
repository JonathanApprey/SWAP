"""
Tests for SWAP - Scientific Workflow Automation Platform

Includes unit tests for audit system, ML components, and integration tests.
"""

import hashlib
import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

# ============================================================
# Audit Logger Tests
# ============================================================


class TestAuditLogger:
    """Tests for cryptographic audit logging."""

    def test_compute_hash_deterministic(self):
        """Hash computation should be deterministic."""
        from src.audit.logger import AuditLogger

        data = {"key": "value", "number": 42}
        hash1 = AuditLogger.compute_hash(data)
        hash2 = AuditLogger.compute_hash(data)

        assert hash1 == hash2

    def test_compute_hash_order_independent(self):
        """Hash should be independent of key order."""
        from src.audit.logger import AuditLogger

        data1 = {"a": 1, "b": 2}
        data2 = {"b": 2, "a": 1}

        assert AuditLogger.compute_hash(data1) == AuditLogger.compute_hash(data2)

    def test_compute_hash_different_data(self):
        """Different data should produce different hashes."""
        from src.audit.logger import AuditLogger

        data1 = {"key": "value1"}
        data2 = {"key": "value2"}

        assert AuditLogger.compute_hash(data1) != AuditLogger.compute_hash(data2)

    def test_hash_is_sha256(self):
        """Verify hash is proper SHA-256."""
        from src.audit.logger import AuditLogger

        data = {"test": "data"}
        result = AuditLogger.compute_hash(data)

        # SHA-256 produces 64 hex characters
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)


# ============================================================
# LSM Model Tests
# ============================================================


class TestMCDropoutLSM:
    """Tests for the Limited Sample Model."""

    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X = np.random.randn(30, 3)
        y = X[:, 0] * 2 + X[:, 1] * 0.5 + np.random.randn(30) * 0.1
        return X, y

    def test_model_training(self, sample_data):
        """Model should train without errors."""
        from src.ml.lsm_model import MCDropoutLSM

        X, y = sample_data
        model = MCDropoutLSM(input_dim=3, hidden_dims=[8, 4], n_epochs=50)
        metadata = model.train(X, y)

        assert metadata is not None
        assert metadata.version is not None
        assert metadata.training_samples == 30

    def test_prediction_with_uncertainty(self, sample_data):
        """Predictions should include uncertainty estimates."""
        from src.ml.lsm_model import MCDropoutLSM

        X, y = sample_data
        model = MCDropoutLSM(input_dim=3, hidden_dims=[8, 4], n_epochs=50, n_mc_samples=20)
        model.train(X, y)

        result = model.predict(X[:5])

        assert result.mean is not None
        assert result.std is not None
        assert result.confidence_interval_lower is not None
        assert result.confidence_interval_upper is not None
        assert len(result.mean) == 5

    def test_uncertainty_is_positive(self, sample_data):
        """Uncertainty (std) should always be positive."""
        from src.ml.lsm_model import MCDropoutLSM

        X, y = sample_data
        model = MCDropoutLSM(input_dim=3, hidden_dims=[8, 4], n_epochs=50)
        model.train(X, y)

        result = model.predict(X[:5])

        assert np.all(result.std > 0)

    def test_confidence_interval_ordering(self, sample_data):
        """Lower CI should be less than upper CI."""
        from src.ml.lsm_model import MCDropoutLSM

        X, y = sample_data
        model = MCDropoutLSM(input_dim=3, hidden_dims=[8, 4], n_epochs=50)
        model.train(X, y)

        result = model.predict(X[:5])

        assert np.all(result.confidence_interval_lower < result.confidence_interval_upper)

    def test_version_changes_after_training(self, sample_data):
        """Model version should change after retraining."""
        from src.ml.lsm_model import MCDropoutLSM

        X, y = sample_data
        model = MCDropoutLSM(input_dim=3, hidden_dims=[8, 4], n_epochs=50)

        model.train(X, y)
        version1 = model.get_version()

        # Train on different data
        X2 = np.random.randn(30, 3)
        y2 = X2[:, 0] + np.random.randn(30) * 0.1
        model.train(X2, y2)
        version2 = model.get_version()

        assert version1 != version2


# ============================================================
# Evaluation Harness Tests
# ============================================================


class TestEvaluationHarness:
    """Tests for model evaluation utilities."""

    @pytest.fixture
    def sample_data(self):
        """Create sample data for evaluation."""
        np.random.seed(42)
        X = np.random.randn(50, 3)
        y = X[:, 0] * 2 + X[:, 1] * 0.5 + np.random.randn(50) * 0.1
        return X, y

    def test_evaluate_returns_metrics(self, sample_data):
        """Evaluation should return all expected metrics."""
        from src.ml.evaluation import EvaluationHarness

        X, y = sample_data
        harness = EvaluationHarness(n_folds=3)

        metrics = harness.evaluate(X, y, {"hidden_dims": [8], "n_epochs": 30})

        assert hasattr(metrics, "rmse")
        assert hasattr(metrics, "mae")
        assert hasattr(metrics, "r2")
        assert hasattr(metrics, "calibration_error")
        assert hasattr(metrics, "coverage_95")

    def test_coverage_in_valid_range(self, sample_data):
        """Coverage should be between 0 and 1."""
        from src.ml.evaluation import EvaluationHarness

        X, y = sample_data
        harness = EvaluationHarness(n_folds=3)

        metrics = harness.evaluate(X, y, {"hidden_dims": [8], "n_epochs": 30})

        assert 0 <= metrics.coverage_95 <= 1


class TestDriftDetector:
    """Tests for distribution drift detection."""

    def test_no_drift_on_same_distribution(self):
        """Same distribution should not trigger drift."""
        from src.ml.evaluation import DriftDetector

        np.random.seed(42)
        X_train = np.random.randn(100, 3)
        X_test = np.random.randn(50, 3)

        detector = DriftDetector(threshold=3.0)
        detector.fit(X_train)
        result = detector.detect(X_test)

        assert not result.is_drifted

    def test_drift_on_shifted_distribution(self):
        """Shifted distribution should trigger drift."""
        from src.ml.evaluation import DriftDetector

        np.random.seed(42)
        X_train = np.random.randn(100, 3)
        X_test = np.random.randn(50, 3) + 10  # Large shift

        detector = DriftDetector(threshold=2.0)
        detector.fit(X_train)
        result = detector.detect(X_test)

        assert result.is_drifted


# ============================================================
# Pydantic Schema Tests
# ============================================================


class TestSchemas:
    """Tests for API schema validation."""

    def test_experiment_create_valid(self):
        """Valid experiment creation should pass."""
        from src.api.schemas import ExperimentCreate

        data = ExperimentCreate(
            name="Test Experiment",
            description="A test",
            config={"param": 1},
        )

        assert data.name == "Test Experiment"

    def test_experiment_create_invalid_name(self):
        """Invalid characters in name should fail."""
        from src.api.schemas import ExperimentCreate

        with pytest.raises(ValueError):
            ExperimentCreate(name="Test <script>", config={})

    def test_measurement_value_finite(self):
        """Measurement values must be finite."""
        from src.api.schemas import DataUnit, MeasurementValue

        with pytest.raises(ValueError):
            MeasurementValue(value=float("nan"), unit=DataUnit.MOLAR)

        with pytest.raises(ValueError):
            MeasurementValue(value=float("inf"), unit=DataUnit.MOLAR)

    def test_execute_request_non_empty_input(self):
        """Execute request must have non-empty input data."""
        from src.api.schemas import ExecuteRequest

        with pytest.raises(ValueError):
            ExecuteRequest(
                experiment_id=uuid.uuid4(),
                input_data={},
            )


# ============================================================
# Integration Tests
# ============================================================


class TestAPIIntegration:
    """Integration tests for the API endpoints."""

    @pytest.fixture
    def client(self):
        """Create test client."""
        from fastapi.testclient import TestClient

        from src.main import app

        return TestClient(app)

    def test_health_endpoint(self, client):
        """Health endpoint should return 200."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_predict_endpoint(self, client):
        """Predict endpoint should return prediction with uncertainty."""
        response = client.post(
            "/api/v1/predict",
            json={
                "features": {"x1": 0.5, "x2": 1.0, "x3": -0.5, "x4": 0.0, "x5": 0.2},
                "return_uncertainty": True,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "uncertainty" in data
        assert "audit_hash" in data
