"""
Audit Logger Module

Provides cryptographic audit logging for all critical operations.
Ensures every input/output is hashed for traceability and immutability.
"""

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import get_settings
from src.models import AuditAction, AuditLog

logger = structlog.get_logger(__name__)


class AuditLogger:
    """
    Cryptographic audit logger for high-stakes AI operations.

    Every operation that affects state or produces predictions
    is recorded with a SHA-256 hash of the payload for verification.
    """

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.settings = get_settings()
        self._code_version: str | None = None

    @property
    def code_version(self) -> str | None:
        """Get the current git commit hash for code versioning."""
        if self._code_version is None:
            try:
                result = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    self._code_version = result.stdout.strip()[:40]
            except Exception:
                self._code_version = "unknown"
        return self._code_version

    @staticmethod
    def compute_hash(data: Any) -> str:
        """
        Compute SHA-256 hash of any JSON-serializable data.

        Args:
            data: Any JSON-serializable Python object

        Returns:
            Hex-encoded SHA-256 hash string
        """
        # Ensure deterministic JSON serialization
        serialized = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    async def log(
        self,
        action: AuditAction,
        payload: dict[str, Any],
        run_id: uuid.UUID | None = None,
        actor_id: str = "system",
        actor_type: str = "system",
    ) -> AuditLog:
        """
        Create an immutable audit log entry.

        Args:
            action: The type of action being logged
            payload: The data to record (will be hashed)
            run_id: Optional link to a specific Run
            actor_id: Identifier of who performed the action
            actor_type: Type of actor (user, system, api, etc.)

        Returns:
            The created AuditLog entry
        """
        payload_hash = self.compute_hash(payload)

        audit_entry = AuditLog(
            run_id=run_id,
            action=action,
            actor_id=actor_id,
            actor_type=actor_type,
            payload=payload,
            payload_hash=payload_hash,
            code_version=self.code_version,
            timestamp=datetime.now(timezone.utc),
        )

        self.session.add(audit_entry)

        await logger.ainfo(
            "audit_log_created",
            action=action.value,
            payload_hash=payload_hash,
            run_id=str(run_id) if run_id else None,
            code_version=self.code_version,
        )

        return audit_entry

    async def log_inference(
        self,
        run_id: uuid.UUID,
        input_data: dict[str, Any],
        output_data: dict[str, Any],
        model_version: str,
        model_config: dict[str, Any],
        uncertainty: dict[str, Any] | None = None,
    ) -> AuditLog:
        """
        Log a model inference with full traceability.

        This is the critical audit point for AI decisions.
        All inputs, outputs, model version, and configuration
        are cryptographically hashed together.

        Args:
            run_id: The run this inference belongs to
            input_data: Model input
            output_data: Model predictions
            model_version: Version string of the model
            model_config: Model configuration used
            uncertainty: Optional uncertainty estimates

        Returns:
            The created AuditLog entry
        """
        payload = {
            "input_data": input_data,
            "input_hash": self.compute_hash(input_data),
            "output_data": output_data,
            "output_hash": self.compute_hash(output_data),
            "model_version": model_version,
            "model_config": model_config,
            "model_config_hash": self.compute_hash(model_config),
            "uncertainty": uncertainty,
            "inference_timestamp": datetime.now(timezone.utc).isoformat(),
        }

        return await self.log(
            action=AuditAction.MODEL_INFERENCE,
            payload=payload,
            run_id=run_id,
            actor_type="model",
        )

    async def log_data_ingestion(
        self,
        run_id: uuid.UUID,
        data: dict[str, Any],
        source: str,
        actor_id: str = "api",
    ) -> AuditLog:
        """
        Log data ingestion with hash for integrity verification.

        Args:
            run_id: The run this data belongs to
            data: The ingested data
            source: Where the data came from
            actor_id: Who submitted the data

        Returns:
            The created AuditLog entry
        """
        payload = {
            "data_hash": self.compute_hash(data),
            "data_size_bytes": len(json.dumps(data, default=str)),
            "source": source,
            "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
        }

        return await self.log(
            action=AuditAction.DATA_INGESTED,
            payload=payload,
            run_id=run_id,
            actor_id=actor_id,
            actor_type="api",
        )


def create_audit_logger(session: AsyncSession) -> AuditLogger:
    """Factory function for creating AuditLogger instances."""
    return AuditLogger(session)
