"""
Celery Worker Tasks for SWAP

Asynchronous task execution for long-running workflow operations
with failure handling and exponential backoff.
"""

import asyncio
import uuid
from datetime import datetime, timezone

import structlog
from celery import Celery
from celery.exceptions import MaxRetriesExceededError

from src.config import get_settings

settings = get_settings()
logger = structlog.get_logger(__name__)

# Initialize Celery
celery_app = Celery(
    "swap_worker",
    broker=str(settings.redis_url),
    backend=str(settings.redis_url),
)

# Configure Celery
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_default_queue="swap_default",
    task_queues={
        "swap_default": {},
        "swap_priority": {},
        "swap_inference": {},
    },
)


def run_async(coro):
    """Helper to run async code in Celery tasks."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=600,
    retry_jitter=True,
)
def execute_workflow_task(self, run_id: str) -> dict:
    """
    Execute a workflow run asynchronously.

    Handles the actual computation with retry logic
    and exponential backoff for transient failures.

    Args:
        run_id: UUID of the Run to execute

    Returns:
        dict with execution results
    """
    task_id = self.request.id
    logger.info(
        "Starting workflow execution",
        run_id=run_id,
        task_id=task_id,
        retry_count=self.request.retries,
    )

    try:
        result = run_async(_execute_workflow_impl(run_id))
        logger.info("Workflow execution completed", run_id=run_id, task_id=task_id)
        return result

    except MaxRetriesExceededError:
        logger.error(
            "Workflow execution failed after max retries",
            run_id=run_id,
            task_id=task_id,
        )
        run_async(_mark_run_failed(run_id, "Max retries exceeded"))
        raise

    except Exception as e:
        logger.warning(
            "Workflow execution failed, will retry",
            run_id=run_id,
            task_id=task_id,
            error=str(e),
            retry_count=self.request.retries,
        )
        raise


async def _execute_workflow_impl(run_id: str) -> dict:
    """
    Internal implementation of workflow execution.

    This is where the actual scientific computation happens.
    """
    from src.audit.logger import AuditLogger
    from src.models import AuditAction, Run, RunStatus, get_session_factory

    session_factory = get_session_factory()

    async with session_factory() as session:
        from sqlalchemy import select

        # Get the run
        result = await session.execute(select(Run).where(Run.id == uuid.UUID(run_id)))
        run = result.scalar_one_or_none()

        if not run:
            raise ValueError(f"Run {run_id} not found")

        # Update status to running
        run.status = RunStatus.RUNNING
        run.started_at = datetime.now(timezone.utc)
        await session.commit()

        audit = AuditLogger(session)

        try:
            # === PLACEHOLDER: Actual workflow execution ===
            # In production, this would:
            # 1. Load the experiment configuration
            # 2. Execute each workflow step
            # 3. Run the LSM model for inference
            # 4. Collect and store results

            # Simulate some work
            import time

            time.sleep(2)

            # Mock output
            output_data = {
                "prediction": 0.85,
                "confidence": 0.92,
                "metadata": {
                    "execution_time_seconds": 2.0,
                    "steps_executed": 3,
                },
            }
            uncertainty = {
                "std": 0.08,
                "confidence_interval_95": [0.69, 1.01],
            }

            # Update run with results
            run.output_data = output_data
            run.output_data_hash = AuditLogger.compute_hash(output_data)
            run.uncertainty_estimates = uncertainty
            run.status = RunStatus.SUCCESS
            run.completed_at = datetime.now(timezone.utc)

            # Log the inference
            await audit.log_inference(
                run_id=run.id,
                input_data=run.input_data,
                output_data=output_data,
                model_version=run.model_version,
                model_config={"type": "lsm_v1"},
                uncertainty=uncertainty,
            )

            # Log completion
            await audit.log(
                action=AuditAction.RUN_COMPLETED,
                payload={
                    "output_hash": run.output_data_hash,
                    "execution_time_seconds": 2.0,
                },
                run_id=run.id,
            )

            await session.commit()

            return {
                "status": "success",
                "run_id": run_id,
                "output_hash": run.output_data_hash,
            }

        except Exception as e:
            run.status = RunStatus.FAILED
            run.error_message = str(e)
            run.completed_at = datetime.now(timezone.utc)

            await audit.log(
                action=AuditAction.RUN_FAILED,
                payload={"error": str(e)},
                run_id=run.id,
            )

            await session.commit()
            raise


async def _mark_run_failed(run_id: str, error_message: str) -> None:
    """Mark a run as failed after max retries."""
    from src.models import Run, RunStatus, get_session_factory

    session_factory = get_session_factory()

    async with session_factory() as session:
        from sqlalchemy import select

        result = await session.execute(select(Run).where(Run.id == uuid.UUID(run_id)))
        run = result.scalar_one_or_none()

        if run:
            run.status = RunStatus.FAILED
            run.error_message = error_message
            run.completed_at = datetime.now(timezone.utc)
            await session.commit()


@celery_app.task(
    bind=True,
    queue="swap_inference",
)
def run_inference_task(self, input_data: dict, model_version: str | None = None) -> dict:
    """
    Standalone inference task for batch predictions.

    Runs on a dedicated inference queue for resource isolation.
    """
    task_id = self.request.id
    logger.info("Starting inference task", task_id=task_id, model_version=model_version)

    result = run_async(_run_inference_impl(input_data, model_version))

    logger.info("Inference task completed", task_id=task_id)
    return result


async def _run_inference_impl(input_data: dict, model_version: str | None) -> dict:
    """Internal implementation of inference."""
    # TODO: Integrate with actual LSM model
    from src.audit.logger import AuditLogger

    prediction = 0.75
    uncertainty = {"std": 0.1}

    return {
        "prediction": prediction,
        "uncertainty": uncertainty,
        "model_version": model_version or "lsm-v0.1.0",
        "input_hash": AuditLogger.compute_hash(input_data),
    }
