"""CrimeScope AI – FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.config import get_config
from backend.database.session import init_db
from backend.ml.predictor import get_predictor
from backend.utils.logging_utils import get_logger, setup_logging

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_config()
    logger.info("Starting %s v%s", cfg.project.name, cfg.project.version)
    init_db()
    get_predictor().load()
    yield
    logger.info("Shutting down CrimeScope AI")


def create_app() -> FastAPI:
    cfg = get_config()
    app = FastAPI(
        title=cfg.api.title,
        description=cfg.project.description,
        version=cfg.project.version,
        docs_url=cfg.api.docs_url,
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
