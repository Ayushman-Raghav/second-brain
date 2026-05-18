from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from contextlib import asynccontextmanager

from app.config import settings
from app.db.qdrant_store import get_client, init_collection
from app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.app_name}")
    client = get_client()
    init_collection(client)
    logger.info("Qdrant ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title=settings.app_name,
    description="Enterprise AI Second Brain — Planner + Generator + Evaluator Agents",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "name": settings.app_name,
        "version": "0.2.0",
        "agents": ["planner", "generator", "evaluator"],
        "docs": "/docs",
        "health": "/api/v1/health",
    }