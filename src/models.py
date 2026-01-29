"""
Database Models for SWAP

Defines the core entities: Experiments, Runs, and AuditLogs.
Uses SQLAlchemy 2.0 async patterns with strict integrity constraints.
"""

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncAttrs, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from src.config import get_settings


class Base(AsyncAttrs, DeclarativeBase):
    """Base class for all database models."""

    pass


class ExperimentStatus(str, Enum):
    """Status of an experiment."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RunStatus(str, Enum):
    """Status of a workflow run."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


class AuditAction(str, Enum):
    """Types of auditable actions."""

    EXPERIMENT_CREATED = "experiment.created"
    EXPERIMENT_UPDATED = "experiment.updated"
    RUN_STARTED = "run.started"
    RUN_COMPLETED = "run.completed"
    RUN_FAILED = "run.failed"
    MODEL_INFERENCE = "model.inference"
    DATA_INGESTED = "data.ingested"


class Experiment(Base):
    """
    An Experiment represents a scientific workflow definition.

    Contains the configuration, parameters, and metadata for
    reproducible scientific computations.
    """

    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Configuration stored as JSON for flexibility
    config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    # Workflow definition
    workflow_definition: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )

    # Status tracking
    status: Mapped[ExperimentStatus] = mapped_column(
        String(50), default=ExperimentStatus.PENDING, nullable=False
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    # Relationships
    runs: Mapped[list["Run"]] = relationship("Run", back_populates="experiment", lazy="selectin")

    __table_args__ = (Index("ix_experiments_status_created", "status", "created_at"),)


class Run(Base):
    """
    A Run represents a single execution of an Experiment.

    Tracks input data, output results, and execution metadata
    with full audit trail support.
    """

    __tablename__ = "runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )

    # Foreign key to experiment
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False
    )

    # Input data hash for traceability
    input_data_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    input_data: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)

    # Model information for reproducibility
    model_version: Mapped[str] = mapped_column(String(255), nullable=False)
    model_config_hash: Mapped[str] = mapped_column(String(64), nullable=False)

    # Output results
    output_data: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    output_data_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Uncertainty quantification (critical for LSM)
    uncertainty_estimates: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Status and error tracking
    status: Mapped[RunStatus] = mapped_column(
        String(50), default=RunStatus.QUEUED, nullable=False
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Execution timing
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    experiment: Mapped["Experiment"] = relationship("Experiment", back_populates="runs")
    audit_logs: Mapped[list["AuditLog"]] = relationship(
        "AuditLog", back_populates="run", lazy="selectin"
    )

    __table_args__ = (
        Index("ix_runs_experiment_status", "experiment_id", "status"),
        Index("ix_runs_input_hash", "input_data_hash"),
    )


class AuditLog(Base):
    """
    Immutable audit log for all critical operations.

    Every model inference, data ingestion, and state change
    is recorded here with cryptographic hashes for verification.
    """

    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )

    # Link to run (optional, some audits are system-level)
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id", ondelete="SET NULL"), nullable=True
    )

    # Action classification
    action: Mapped[AuditAction] = mapped_column(String(100), nullable=False, index=True)

    # Actor information
    actor_id: Mapped[str] = mapped_column(String(255), nullable=False, default="system")
    actor_type: Mapped[str] = mapped_column(String(50), nullable=False, default="system")

    # Payload with cryptographic integrity
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # Git/code version for reproducibility
    code_version: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Timestamp (immutable)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    # Relationships
    run: Mapped["Run | None"] = relationship("Run", back_populates="audit_logs")

    __table_args__ = (
        Index("ix_audit_logs_action_timestamp", "action", "timestamp"),
        Index("ix_audit_logs_run_id", "run_id"),
    )


# Database engine factory
def get_engine():
    """Create async database engine."""
    settings = get_settings()
    return create_async_engine(
        str(settings.database_url),
        echo=settings.debug,
        pool_pre_ping=True,
    )


def get_session_factory():
    """Create async session factory."""
    engine = get_engine()
    return async_sessionmaker(engine, expire_on_commit=False)
