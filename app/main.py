import asyncio

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from contextlib import asynccontextmanager
from pathlib import Path
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.api.limiter import limiter
from app.api.routes import router
from app.api.connector_routes import router as connector_router
from app.api.conversation_routes import router as conversation_router
from app.api.observability_routes import router as observability_router
from app.evaluation.benchmark_report import router as benchmark_router
from app.api.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.app_name}")
    from app.db.turbovec_store import get_index
    get_index()
    logger.info("Turbovec index ready")

    from app.retrieval.searcher import load_bm25_corpus
    load_bm25_corpus()

    from app.ingestion.job_queue import IngestionQueue, JobStatusStore, IngestionWorker
    status_store = JobStatusStore()
    queue = IngestionQueue(status_store=status_store)
    worker = IngestionWorker(queue, status_store)
    worker_task = asyncio.create_task(worker.start())
    app.state.ingestion_queue = queue
    app.state.ingestion_status = status_store
    logger.info("Ingestion worker started")

    yield

    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass
    logger.info("Shutting down")


app = FastAPI(
    title=settings.app_name,
    description="Enterprise AI Second Brain — Planner + Generator + Evaluator Agents",
    version="0.2.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(router, prefix="/api/v1")
app.include_router(connector_router, prefix="/api/v1")
app.include_router(conversation_router, prefix="/api/v1")
app.include_router(observability_router, prefix="/api/v1")
app.include_router(benchmark_router, prefix="/api/v1")

_static_dir = Path(__file__).parent / "static"
_static_dir.mkdir(exist_ok=True)
app.mount("/dashboard", StaticFiles(directory=str(_static_dir), html=True), name="dashboard")


@app.get("/")
def root():
    return {
        "name": settings.app_name,
        "version": "0.2.0",
        "agents": ["planner", "generator", "evaluator"],
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/query")
def query_page():
    return FileResponse(str(_static_dir / "query.html"))
