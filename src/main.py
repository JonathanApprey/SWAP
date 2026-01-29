"""
SWAP - Scientific Workflow Automation Platform

Main FastAPI application entry point with OpenTelemetry
instrumentation and structured logging.
"""

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from src.api import router
from src.config import get_settings


def configure_logging() -> None:
    """Configure structured logging with structlog."""
    import logging

    # Map log level string to logging constant
    log_level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    log_level = log_level_map.get(get_settings().log_level, logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
            if get_settings().log_format == "json"
            else structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def configure_tracing(app: FastAPI) -> None:
    """Configure OpenTelemetry tracing."""
    settings = get_settings()

    # Create tracer provider
    resource = Resource(attributes={SERVICE_NAME: settings.app_name})
    provider = TracerProvider(resource=resource)

    # Add console exporter for development
    if settings.environment == "development":
        processor = BatchSpanProcessor(ConsoleSpanExporter())
        provider.add_span_processor(processor)

    trace.set_tracer_provider(provider)

    # Instrument FastAPI
    FastAPIInstrumentor.instrument_app(app)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    # Configure logging first
    configure_logging()

    logger = structlog.get_logger(__name__)
    logger.info(
        "Starting SWAP",
        version=settings.app_version,
        environment=settings.environment,
    )

    app = FastAPI(
        title="SWAP - Scientific Workflow Automation Platform",
        description=(
            "Audit-ready AI automation for science. "
            "Built with Limited Sample Models (LSM) for high-stakes environments."
        ),
        version=settings.app_version,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url="/redoc" if settings.environment != "production" else None,
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Configure tracing
    configure_tracing(app)

    # Include API routes
    app.include_router(router, prefix="/api/v1")

    @app.on_event("startup")
    async def startup_event() -> None:
        """Initialize resources on startup."""
        logger.info("SWAP API started successfully")

    @app.on_event("shutdown")
    async def shutdown_event() -> None:
        """Cleanup resources on shutdown."""
        logger.info("SWAP API shutting down")

    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=get_settings().environment == "development",
    )
