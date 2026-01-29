# SWAP - Scientific Workflow Automation Platform

> **Audit-ready AI automation for science.** Built with Limited Sample Models (LSM) for high-stakes environments where data is scarce, accuracy is critical, and systems must be traceable.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-00a393.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org)

## 🎯 What is SWAP?

SWAP is a next-generation AI automation platform designed for **science and industry** workflows. Unlike traditional ML systems, SWAP is built for environments where:

- **Data is Scarce**: Our LSM (Limited Sample Model) architecture is optimized for learning from <50 samples
- **Accuracy is Critical**: Every prediction includes uncertainty quantification
- **Audit Trails are Required**: Cryptographic hashing ensures full traceability of all AI decisions

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        API Gateway                          │
│                     (FastAPI + OpenTelemetry)               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐   │
│  │   Workflow    │  │    Audit      │  │   Inference   │   │
│  │    Engine     │  │    Engine     │  │    Service    │   │
│  │  (Celery)     │  │ (SHA-256)     │  │  (LSM/BNN)    │   │
│  └───────────────┘  └───────────────┘  └───────────────┘   │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│                     Data Layer                              │
│              (PostgreSQL + Redis)                           │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Git

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd SWAP

# Install dependencies
pip install -e ".[dev]"

# Start infrastructure
docker-compose up -d db redis

# Run the API
uvicorn src.main:app --reload
```

### Using the API

```bash
# Create a workflow
curl -X POST http://localhost:8000/api/v1/workflows \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Drug Binding Prediction",
    "description": "Predict protein-ligand binding affinity",
    "config": {"model_type": "lsm_v1"}
  }'

# Run inference with uncertainty
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {"x1": 0.5, "x2": 1.2, "x3": -0.3, "x4": 0.8, "x5": 0.1},
    "return_uncertainty": true
  }'
```

## 🔐 Audit-Ready Guarantees

Every operation in SWAP is cryptographically logged:

### What Gets Logged

| Event | Data Captured |
|-------|---------------|
| **Data Ingestion** | SHA-256 hash of input, source, timestamp |
| **Model Inference** | Input hash, output hash, model version, config hash |
| **Workflow Execution** | All intermediate states, error traces |

### Verifying Integrity

```bash
# Get full audit trail for a run
curl http://localhost:8000/api/v1/audit/{run_id}

# Response includes hash verification
{
  "integrity_verified": true,
  "verification_details": {
    "input_data": true,
    "output_data": true,
    "audit_log_xxx": true
  }
}
```

## 🧠 Limited Sample Model (LSM)

Our core ML architecture uses **MC Dropout** for Bayesian uncertainty:

```python
from src.ml import MCDropoutLSM, EvaluationHarness

# Train on scarce data (30 samples)
model = MCDropoutLSM(input_dim=5, hidden_dims=[16, 8])
model.train(X_train, y_train)  # X_train.shape = (30, 5)

# Predict with uncertainty
result = model.predict(X_test)
print(f"Prediction: {result.mean:.3f} ± {result.std:.3f}")
print(f"95% CI: [{result.confidence_interval_lower:.3f}, {result.confidence_interval_upper:.3f}]")
```

### Why Not Just Use GPT?

| Requirement | LLM Wrapper | SWAP LSM |
|-------------|-------------|----------|
| Works with <50 samples | ❌ | ✅ |
| Calibrated uncertainty | ❌ | ✅ |
| Deterministic audit trail | ❌ | ✅ |
| Sub-10ms latency | ❌ | ✅ |
| No external API dependency | ❌ | ✅ |

## 📊 Evaluation & Drift Detection

```python
from src.ml import EvaluationHarness, DriftDetector

# Cross-validation on small datasets
harness = EvaluationHarness(n_folds=5)
metrics = harness.evaluate(X, y)
print(f"RMSE: {metrics.rmse:.4f}")
print(f"95% Coverage: {metrics.coverage_95:.2%}")  # Should be ~0.95

# Monitor for distribution shift
detector = DriftDetector(threshold=2.0)
detector.fit(X_train)
drift_result = detector.detect(X_production)
if drift_result.is_drifted:
    alert("Data distribution has shifted!")
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test categories
pytest tests/test_swap.py::TestAuditLogger -v
pytest tests/test_swap.py::TestMCDropoutLSM -v
```

## 📁 Project Structure

```
SWAP/
├── src/
│   ├── api/              # FastAPI routes & schemas
│   │   ├── routes.py     # API endpoints
│   │   └── schemas.py    # Pydantic models
│   ├── audit/            # Cryptographic audit system
│   │   └── logger.py     # AuditLogger implementation
│   ├── ml/               # Machine learning components
│   │   ├── lsm_model.py  # LSM implementation (PyTorch)
│   │   ├── inference.py  # Inference service
│   │   └── evaluation.py # Evaluation harness
│   ├── worker/           # Async task execution
│   │   └── tasks.py      # Celery tasks
│   ├── config.py         # Configuration (12-factor)
│   ├── models.py         # SQLAlchemy models
│   └── main.py           # FastAPI entry point
├── tests/                # Test suite
├── Dockerfile            # Multi-stage production build
├── docker-compose.yml    # Local development stack
└── pyproject.toml        # Python packaging
```

## 🔧 Configuration

All configuration via environment variables (12-factor app):

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql+asyncpg://...` | PostgreSQL connection |
| `REDIS_URL` | `redis://localhost:6379` | Redis for task queue |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `ENVIRONMENT` | `development` | dev/staging/production |
| `AUDIT_ENABLED` | `true` | Enable audit logging |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing`)
3. Install pre-commit hooks (`pre-commit install`)
4. Make your changes
5. Run tests (`pytest`)
6. Submit a pull request

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---


