"""FastAPI application entrypoint."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import BASE_DIR, get_settings
from app.logging_config import configure_logging
from app.presentation.api.v1.health import router as v1_system_router
from app.presentation.api.v1.platform import router as v1_platform_router


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, log_dir=BASE_DIR / "logs")
    logger = logging.getLogger(__name__)

    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="SME Credit Risk & Cash Flow Intelligence Platform API",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(v1_system_router, prefix=settings.api_v1_prefix)
    application.include_router(v1_platform_router, prefix=settings.api_v1_prefix)
    logger.info(
        "Initialized %s in %s mode (API prefix: %s)",
        settings.app_name,
        settings.app_env,
        settings.api_v1_prefix,
    )
    return application


app = create_app()
