"""
Pydantic Schemas for SWAP API

Strict type validation for scientific data with custom validators
for units, ranges, and data integrity.
"""

import uuid
from datetime import datetime
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# === Base Schemas ===


class DataUnit(str, Enum):
    """Supported measurement units for scientific data."""

    MOLAR = "M"
    MILLIMOLAR = "mM"
    MICROMOLAR = "uM"
    NANOMOLAR = "nM"
    GRAM = "g"
    MILLIGRAM = "mg"
    MICROGRAM = "ug"
    CELSIUS = "C"
    KELVIN = "K"
    PASCAL = "Pa"
    PH = "pH"
    PERCENT = "%"
    ARBITRARY = "AU"


class MeasurementValue(BaseModel):
    """A measurement with value, unit, and optional uncertainty."""

    value: float
    unit: DataUnit
    uncertainty: float | None = Field(default=None, ge=0)

    @field_validator("value")
    @classmethod
    def validate_finite(cls, v: float) -> float:
        """Ensure values are finite (no NaN or Inf)."""
        import math

        if not math.isfinite(v):
            raise ValueError("Value must be finite (no NaN or Infinity)")
        return v


# === Experiment Schemas ===


class WorkflowStep(BaseModel):
    """A single step in a workflow definition."""

    name: str = Field(..., min_length=1, max_length=100)
    type: str = Field(..., pattern=r"^[a-z_]+$")
    parameters: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)


class ExperimentCreate(BaseModel):
    """Schema for creating a new experiment/workflow."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: Annotated[str, Field(min_length=1, max_length=255)]
    description: str | None = Field(default=None, max_length=5000)
    config: dict[str, Any] = Field(default_factory=dict)
    workflow_definition: dict[str, list[WorkflowStep]] = Field(
        default_factory=lambda: {"steps": []}
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Ensure name is alphanumeric with allowed separators."""
        import re

        if not re.match(r"^[\w\s\-\.]+$", v):
            raise ValueError("Name can only contain letters, numbers, spaces, hyphens, underscores, and periods")
        return v


class ExperimentResponse(BaseModel):
    """Response schema for experiment data."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    config: dict[str, Any]
    workflow_definition: dict[str, Any]
    status: str
    created_at: datetime
    updated_at: datetime


# === Run / Execution Schemas ===


class ExecuteRequest(BaseModel):
    """Request to execute a workflow with input data."""

    experiment_id: uuid.UUID
    input_data: dict[str, Any] = Field(..., description="Input data for the workflow")
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("input_data")
    @classmethod
    def validate_input_not_empty(cls, v: dict[str, Any]) -> dict[str, Any]:
        """Ensure input data is not empty."""
        if not v:
            raise ValueError("Input data cannot be empty")
        return v


class RunResponse(BaseModel):
    """Response schema for a workflow run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    experiment_id: uuid.UUID
    input_data_hash: str
    status: str
    output_data: dict[str, Any] | None
    uncertainty_estimates: dict[str, Any] | None
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime


class RunStatusResponse(BaseModel):
    """Lightweight status response for polling."""

    id: uuid.UUID
    status: str
    progress_percent: int = Field(ge=0, le=100, default=0)


# === Audit Schemas ===


class AuditLogResponse(BaseModel):
    """Response schema for audit log entries."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID | None
    action: str
    actor_id: str
    actor_type: str
    payload: dict[str, Any]
    payload_hash: str
    code_version: str | None
    timestamp: datetime


class AuditTraceabilityReport(BaseModel):
    """Full traceability report for an experiment run."""

    run: RunResponse
    experiment: ExperimentResponse
    audit_logs: list[AuditLogResponse]
    integrity_verified: bool = Field(
        description="Whether all hashes have been verified"
    )
    verification_details: dict[str, bool] = Field(
        default_factory=dict,
        description="Hash verification status for each component"
    )


# === Prediction / Inference Schemas ===


class PredictionRequest(BaseModel):
    """Request for model prediction/inference."""

    features: dict[str, float | list[float]] = Field(
        ..., description="Feature values for prediction"
    )
    return_uncertainty: bool = Field(
        default=True, description="Whether to return uncertainty estimates"
    )
    model_version: str | None = Field(
        default=None, description="Specific model version to use"
    )


class PredictionResponse(BaseModel):
    """Response from model prediction including uncertainty."""

    prediction: float | list[float]
    uncertainty: dict[str, float | list[float]] | None = Field(
        default=None, description="Uncertainty estimates (std, confidence intervals)"
    )
    model_version: str
    inference_time_ms: float
    audit_hash: str = Field(description="Hash of the full audit log entry")


# === Health / Status Schemas ===


class HealthResponse(BaseModel):
    """API health check response."""

    status: str = "healthy"
    version: str
    database_connected: bool
    redis_connected: bool
    timestamp: datetime
