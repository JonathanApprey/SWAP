"""
FastAPI Routes for SWAP

Implements the core API endpoints for workflow management,
execution, and audit trail access.
"""

import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    AuditLogResponse,
    AuditTraceabilityReport,
    ExperimentCreate,
    ExperimentResponse,
    ExecuteRequest,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    RunResponse,
)
from src.audit.logger import AuditLogger, create_audit_logger
from src.config import get_settings
from src.models import AuditAction, AuditLog, Experiment, Run, RunStatus, get_session_factory

router = APIRouter()


# === Dependency Injection ===


async def get_db_session() -> AsyncSession:
    """Get database session for request."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        yield session


async def get_audit_logger(
    session: AsyncSession = Depends(get_db_session),
) -> AuditLogger:
    """Get audit logger instance."""
    return create_audit_logger(session)


# === Health Endpoints ===


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Check API health and connectivity.

    Returns status of database and Redis connections.
    """
    settings = get_settings()

    # TODO: Actually check connections in production
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        database_connected=True,  # Placeholder
        redis_connected=True,  # Placeholder
        timestamp=datetime.now(timezone.utc),
    )


# === Workflow / Experiment Endpoints ===


@router.post(
    "/workflows",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Workflows"],
)
async def create_workflow(
    payload: ExperimentCreate,
    session: AsyncSession = Depends(get_db_session),
    audit: AuditLogger = Depends(get_audit_logger),
) -> Experiment:
    """
    Create a new scientific workflow/experiment.

    Defines the pipeline configuration and workflow steps
    that can be executed with input data.
    """
    experiment = Experiment(
        name=payload.name,
        description=payload.description,
        config=payload.config,
        workflow_definition=payload.workflow_definition,
    )

    session.add(experiment)

    # Audit the creation
    await audit.log(
        action=AuditAction.EXPERIMENT_CREATED,
        payload={
            "experiment_name": payload.name,
            "config": payload.config,
            "workflow_definition": payload.workflow_definition,
        },
    )

    await session.commit()
    await session.refresh(experiment)

    return experiment


@router.get("/workflows/{workflow_id}", response_model=ExperimentResponse, tags=["Workflows"])
async def get_workflow(
    workflow_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> Experiment:
    """Get a workflow by ID."""
    result = await session.execute(select(Experiment).where(Experiment.id == workflow_id))
    experiment = result.scalar_one_or_none()

    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Workflow {workflow_id} not found",
        )

    return experiment


# === Execution Endpoints ===


@router.post(
    "/execute",
    response_model=RunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Execution"],
)
async def execute_workflow(
    payload: ExecuteRequest,
    session: AsyncSession = Depends(get_db_session),
    audit: AuditLogger = Depends(get_audit_logger),
) -> Run:
    """
    Execute a workflow with provided input data.

    Creates a new Run and queues it for asynchronous execution.
    The response includes a run ID for status polling.
    """
    # Verify experiment exists
    result = await session.execute(
        select(Experiment).where(Experiment.id == payload.experiment_id)
    )
    experiment = result.scalar_one_or_none()

    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment {payload.experiment_id} not found",
        )

    # Compute input hash for traceability
    input_hash = AuditLogger.compute_hash(payload.input_data)

    # Create the run
    run = Run(
        experiment_id=payload.experiment_id,
        input_data=payload.input_data,
        input_data_hash=input_hash,
        model_version="v0.1.0",  # Would be dynamic in production
        model_config_hash=AuditLogger.compute_hash(payload.parameters),
        status=RunStatus.QUEUED,
    )

    session.add(run)
    await session.flush()  # Get the ID

    # Audit the run start
    await audit.log(
        action=AuditAction.RUN_STARTED,
        payload={
            "experiment_id": str(payload.experiment_id),
            "input_hash": input_hash,
            "parameters": payload.parameters,
        },
        run_id=run.id,
    )

    # Log data ingestion
    await audit.log_data_ingestion(
        run_id=run.id,
        data=payload.input_data,
        source="api",
    )

    await session.commit()
    await session.refresh(run)

    # TODO: Queue the actual execution via Celery
    # execute_workflow_task.delay(str(run.id))

    return run


@router.get("/runs/{run_id}", response_model=RunResponse, tags=["Execution"])
async def get_run(
    run_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> Run:
    """Get the status and results of a workflow run."""
    result = await session.execute(select(Run).where(Run.id == run_id))
    run = result.scalar_one_or_none()

    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run {run_id} not found",
        )

    return run


# === Audit Endpoints ===


@router.get("/audit/{run_id}", response_model=AuditTraceabilityReport, tags=["Audit"])
async def get_audit_trail(
    run_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, Any]:
    """
    Get full traceability report for a run.

    Includes all audit logs, hash verifications, and
    the complete chain of custody for the data.
    """
    # Get the run
    result = await session.execute(
        select(Run).where(Run.id == run_id)
    )
    run = result.scalar_one_or_none()

    if not run:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Run {run_id} not found",
        )

    # Get the experiment
    result = await session.execute(
        select(Experiment).where(Experiment.id == run.experiment_id)
    )
    experiment = result.scalar_one_or_none()

    # Get all audit logs for this run
    result = await session.execute(
        select(AuditLog)
        .where(AuditLog.run_id == run_id)
        .order_by(AuditLog.timestamp)
    )
    audit_logs = result.scalars().all()

    # Verify all hashes
    verification_details: dict[str, bool] = {}

    # Verify input data hash
    current_input_hash = AuditLogger.compute_hash(run.input_data)
    verification_details["input_data"] = current_input_hash == run.input_data_hash

    # Verify output data hash if present
    if run.output_data and run.output_data_hash:
        current_output_hash = AuditLogger.compute_hash(run.output_data)
        verification_details["output_data"] = current_output_hash == run.output_data_hash

    # Verify audit log payload hashes
    for log in audit_logs:
        current_hash = AuditLogger.compute_hash(log.payload)
        verification_details[f"audit_log_{log.id}"] = current_hash == log.payload_hash

    integrity_verified = all(verification_details.values())

    return {
        "run": run,
        "experiment": experiment,
        "audit_logs": audit_logs,
        "integrity_verified": integrity_verified,
        "verification_details": verification_details,
    }


# === Prediction / Inference Endpoints ===


@router.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(
    payload: PredictionRequest,
) -> dict[str, Any]:
    """
    Run inference using the Limited Sample Model.

    Returns predictions with uncertainty quantification
    and a hash for audit trail verification.
    """
    import time

    start_time = time.perf_counter()

    # TODO: Load actual model and run inference
    # For now, return mock prediction
    model_version = "lsm-v0.1.0"

    # Mock prediction with uncertainty
    prediction = 0.75
    uncertainty = {
        "std": 0.12,
        "confidence_interval_95": [0.51, 0.99],
    }

    inference_time_ms = (time.perf_counter() - start_time) * 1000

    # Create audit entry for this inference
    audit_payload = {
        "input_features": payload.features,
        "prediction": prediction,
        "uncertainty": uncertainty,
        "model_version": model_version,
    }
    audit_hash = AuditLogger.compute_hash(audit_payload)

    # Note: In production, this would log to database
    # For demo, we just return the response

    return {
        "prediction": prediction,
        "uncertainty": uncertainty if payload.return_uncertainty else None,
        "model_version": model_version,
        "inference_time_ms": inference_time_ms,
        "audit_hash": audit_hash,
    }

