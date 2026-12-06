from __future__ import annotations

import hmac
import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from boe_rag import __version__
from boe_rag.config import get_settings
from boe_rag.ingest import IngestionService
from boe_rag.logging import configure_logging
from boe_rag.models import JobStatus, SearchFilters
from boe_rag.rag import RAGService
from boe_rag.runtime import get_runtime
from boe_rag.utils import clean_text, parse_iso_date

logger = logging.getLogger(__name__)
settings = get_settings()
configure_logging(settings.log_level, json_logs=settings.app_env == "production")

REQUESTS = Counter("boe_rag_http_requests_total", "HTTP requests", ["endpoint", "status"])
QUERY_DURATION = Histogram("boe_rag_query_duration_seconds", "RAG query duration")
INGESTION_JOBS = Counter("boe_rag_ingestion_jobs_total", "Ingestion jobs", ["kind", "status"])
# La API solo recibe JSON pequeño (consultas de hasta 4000 caracteres, listas de
# identificadores): 1 MiB deja margen de sobra.
MAX_REQUEST_BODY_BYTES = 1024 * 1024


def _query_not_blank(value: str) -> str:
    # RAGService.search limpia la consulta (clean_text) y lanza ValueError si queda
    # vacía: "   " o "  " pasaban min_length=2 y acababan en un 500 del
    # manejador genérico. Se rechazan aquí, como el resto de entradas inválidas (422).
    if not clean_text(value):
        raise ValueError("query must contain text, not only whitespace")
    return value


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=50)
    candidate_k: int | None = Field(default=None, ge=1, le=250)
    filters: SearchFilters | None = None

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        return _query_not_blank(value)


class QueryRequest(BaseModel):
    query: str = Field(min_length=2, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=30)
    filters: SearchFilters | None = None

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        return _query_not_blank(value)


class DayIngestRequest(BaseModel):
    date: str
    sections: list[str] = Field(default_factory=list)
    force: bool = False
    max_items: int | None = Field(default=None, ge=1, le=5000)

    @model_validator(mode="after")
    def valid_date(self) -> DayIngestRequest:
        if not parse_iso_date(self.date):
            raise ValueError("date must use YYYY-MM-DD or YYYYMMDD")
        return self


class RangeIngestRequest(BaseModel):
    from_date: str
    to_date: str
    sections: list[str] = Field(default_factory=list)
    force: bool = False
    max_items_per_day: int | None = Field(default=None, ge=1, le=5000)

    @model_validator(mode="after")
    def valid_range(self) -> RangeIngestRequest:
        start = parse_iso_date(self.from_date)
        end = parse_iso_date(self.to_date)
        if not start or not end:
            raise ValueError("from_date and to_date must use YYYY-MM-DD or YYYYMMDD")
        if start > end:
            raise ValueError("from_date cannot be after to_date")
        if (end - start).days + 1 > settings.max_ingest_range_days:
            raise ValueError(
                f"Date range cannot exceed {settings.max_ingest_range_days} days"
            )
        return self


class ConsolidatedIngestRequest(BaseModel):
    identifiers: list[str] = Field(default_factory=list)
    from_date: str | None = None
    to_date: str | None = None
    query: str | None = None
    limit: int = Field(default=100, ge=-1, le=10000)
    as_of: str | None = None
    force: bool = False

    @model_validator(mode="after")
    def source_is_present(self) -> ConsolidatedIngestRequest:
        if not self.identifiers and not any((self.from_date, self.to_date, self.query)):
            raise ValueError("Provide identifiers or catalog filters")
        start = parse_iso_date(self.from_date) if self.from_date else None
        end = parse_iso_date(self.to_date) if self.to_date else None
        if self.from_date and not start:
            raise ValueError("from_date must use YYYY-MM-DD or YYYYMMDD")
        if self.to_date and not end:
            raise ValueError("to_date must use YYYY-MM-DD or YYYYMMDD")
        if start and end and start > end:
            raise ValueError("from_date cannot be after to_date")
        if self.as_of and not parse_iso_date(self.as_of):
            raise ValueError("as_of must use YYYY-MM-DD or YYYYMMDD")
        return self


class LocalIngestRequest(BaseModel):
    path: str = "/app/data/inbox"
    recursive: bool = True
    force: bool = False


class JobManager:
    # Los trabajos terminados (con su `result` completo) se guardan en memoria:
    # se conservan solo los más recientes para que el proceso no crezca sin límite.
    MAX_FINISHED_JOBS = 200

    def __init__(self, workers: int, max_finished: int = MAX_FINISHED_JOBS) -> None:
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="boe-ingest")
        self.jobs: dict[str, JobStatus] = {}
        self.lock = threading.RLock()
        self.max_finished = max_finished

    def _prune(self) -> None:
        finished = [job_id for job_id, job in self.jobs.items() if job.finished_at is not None]
        for job_id in finished[: max(0, len(finished) - self.max_finished)]:
            del self.jobs[job_id]

    def submit(self, kind: str, task: Callable[[], Any]) -> JobStatus:
        job = JobStatus(id=str(uuid.uuid4()), kind=kind)
        with self.lock:
            self.jobs[job.id] = job
            snapshot = job.model_copy(deep=True)

        def runner() -> None:
            with self.lock:
                job.status = "running"
                job.started_at = datetime.now(UTC).isoformat()
            try:
                raw = task()
                rows = raw if isinstance(raw, list) else [raw]
                serialized = [
                    item.model_dump(mode="json") if hasattr(item, "model_dump") else item
                    for item in rows
                ]
                failed = sum(1 for item in serialized if isinstance(item, dict) and item.get("status") == "failed")
                with self.lock:
                    job.status = "completed" if failed == 0 else "failed"
                    job.total = len(serialized)
                    job.completed = len(serialized) - failed
                    job.failed = failed
                    job.result = {"items": serialized}
                INGESTION_JOBS.labels(kind=kind, status=job.status).inc()
            except Exception as exc:
                with self.lock:
                    job.status = "failed"
                    job.error = str(exc)
                INGESTION_JOBS.labels(kind=kind, status="failed").inc()
            finally:
                with self.lock:
                    job.finished_at = datetime.now(UTC).isoformat()
                    self._prune()

        self.executor.submit(runner)
        # Copia: el hilo del trabajo puede estar mutando `job` mientras se serializa.
        return snapshot

    def get(self, job_id: str) -> JobStatus | None:
        with self.lock:
            job = self.jobs.get(job_id)
            return job.model_copy(deep=True) if job is not None else None

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=False)


jobs = JobManager(settings.max_ingestion_workers)


def _valid_key(provided: str, expected: str) -> bool:
    # Starlette decodifica las cabeceras como latin-1: `encode("latin-1")` recupera
    # los bytes enviados. Se aceptan las dos codificaciones habituales de la clave:
    # UTF-8 (curl, navegadores, httpx) y latin-1 (p. ej. `requests` con un str).
    if not expected:
        return False
    try:
        raw = provided.encode("latin-1")
    except UnicodeEncodeError:
        return False
    candidates = [expected.encode("utf-8")]
    with suppress(UnicodeEncodeError):
        candidates.append(expected.encode("latin-1"))
    # Se evalúan todas las comparaciones (sin cortocircuito) en tiempo constante.
    matches = [hmac.compare_digest(raw, candidate) for candidate in candidates]
    return any(matches)


def require_api_key(x_api_key: str = Header(default="")) -> None:
    if not settings.api_key:
        if settings.app_env == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="API_KEY must be configured in production",
            )
        return
    if not _valid_key(x_api_key, settings.api_key):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


def require_admin_key(x_api_key: str = Header(default="")) -> None:
    expected = settings.admin_api_key
    if not expected:
        # Ingestion endpoints read local files and trigger heavy outbound jobs:
        # never leave them unauthenticated in production or fall back to read-only API_KEY.
        if settings.app_env == "production" or settings.api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ADMIN_API_KEY must be configured",
            )
        return
    if not _valid_key(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid admin API key")


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService(get_runtime())


def _safe_local_path(raw: str) -> Path:
    base = settings.data_dir.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        resolved = candidate.resolve()
    except (ValueError, RuntimeError) as exc:
        # Un NUL en la ruta ("inbox/\u0000x" es JSON válido): resolve() lanza
        # ValueError (embedded null byte), que acababa en el manejador genérico (500).
        # RuntimeError: bucle de enlaces simbólicos (resolve() hasta Python 3.12).
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Local ingestion path is not a valid path",
        ) from exc
    if resolved != base and base not in resolved.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Local ingestion path must be inside DATA_DIR",
        )
    return resolved


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    jobs.close()
    with suppress(Exception):
        get_runtime().close()


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Ingesta, recuperación y RAG jurídico sobre datos del BOE y documentos locales. "
        "Los textos consolidados tienen carácter informativo."
    ),
    lifespan=lifespan,
)
class RequestBodyLimitMiddleware:
    """Reject request bodies above ``max_bytes`` while they are being received.

    FastAPI reads and buffers the whole JSON body before it runs dependencies
    such as require_api_key, so any client, even without a key, could make the
    process hold an arbitrarily large body in memory. A declared Content-Length
    over the limit is answered with 413 before reading anything; a chunked body
    is cut as soon as the received bytes exceed it.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdigit() and int(declared) > self.max_bytes:
            response = JSONResponse(
                status_code=413,
                content={"detail": "Request body too large"},
            )
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="Request body too large",
                    )
            return message

        await self.app(scope, limited_receive, send)


# Se añade antes que CORS para que CORS la envuelva y el 413 lleve sus cabeceras.
app.add_middleware(RequestBodyLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception) -> JSONResponse:
    REQUESTS.labels(endpoint="unhandled", status="500").inc()
    logger.exception("Unhandled API error", exc_info=exc)
    detail = str(exc) if settings.app_env != "production" else "Internal server error"
    return JSONResponse(status_code=500, content={"detail": detail})


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/health/live")
def live() -> dict[str, Any]:
    return {"status": "ok", "version": __version__, "time": datetime.now(UTC).isoformat()}


def _not_ready(detail: Any) -> HTTPException:
    # /health/ready no requiere clave: en producción no se exponen los errores
    # internos del backend vectorial (hosts, DSN, trazas); quedan en el log.
    logger.warning("Readiness check failed: %s", detail)
    if settings.app_env == "production":
        detail = "Service not ready"
    return HTTPException(status_code=503, detail=detail)


@app.get("/health/ready")
async def ready() -> dict[str, Any]:
    try:
        health = await run_in_threadpool(get_runtime().health)
    except Exception as exc:
        raise _not_ready(str(exc)) from exc
    vector_ok = bool(health.get("vector_store", {}).get("ok"))  # type: ignore[union-attr]
    if not vector_ok:
        raise _not_ready(health)
    return {"status": "ready", **health}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    if not settings.enable_metrics:
        raise HTTPException(status_code=404)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/v1/stats", dependencies=[Depends(require_api_key)])
async def stats() -> dict[str, Any]:
    runtime = get_runtime()
    health = await run_in_threadpool(runtime.health)
    return {
        "attribution": "Basado en datos de la Agencia Estatal Boletín Oficial del Estado",
        "legal_notice": "Los textos consolidados tienen carácter meramente informativo.",
        "runtime": health,
        "ingestion": runtime.state.stats(),
    }


@app.post("/api/v1/search", dependencies=[Depends(require_api_key)])
async def search(request: SearchRequest) -> dict[str, Any]:
    service = get_rag_service()
    hits = await run_in_threadpool(
        service.search,
        request.query,
        top_k=request.top_k,
        candidate_k=request.candidate_k,
        filters=request.filters,
    )
    REQUESTS.labels(endpoint="search", status="200").inc()
    return {
        "query": request.query,
        "hits": [hit.model_dump(mode="json") for hit in hits],
        "attribution": "Basado en datos de la Agencia Estatal Boletín Oficial del Estado",
    }


@app.post("/api/v1/query", dependencies=[Depends(require_api_key)])
async def query(request: QueryRequest) -> dict[str, Any]:
    service = get_rag_service()
    with QUERY_DURATION.time():
        answer = await run_in_threadpool(
            service.answer,
            request.query,
            top_k=request.top_k,
            filters=request.filters,
        )
    REQUESTS.labels(endpoint="query", status="200").inc()
    payload = answer.model_dump(mode="json")
    payload["attribution"] = "Basado en datos de la Agencia Estatal Boletín Oficial del Estado"
    return payload


@app.post("/api/v1/ingest/day", dependencies=[Depends(require_admin_key)], status_code=202)
def ingest_day(request: DayIngestRequest) -> JobStatus:
    def task() -> Any:
        with IngestionService(get_runtime()) as service:
            return service.ingest_day(
                request.date,
                sections=request.sections,
                force=request.force,
                max_items=request.max_items,
            )

    return jobs.submit("day", task)


@app.post("/api/v1/ingest/range", dependencies=[Depends(require_admin_key)], status_code=202)
def ingest_range(request: RangeIngestRequest) -> JobStatus:
    def task() -> Any:
        with IngestionService(get_runtime()) as service:
            return service.ingest_range(
                request.from_date,
                request.to_date,
                sections=request.sections,
                force=request.force,
                max_items_per_day=request.max_items_per_day,
            )

    return jobs.submit("range", task)


@app.post(
    "/api/v1/ingest/consolidated",
    dependencies=[Depends(require_admin_key)],
    status_code=202,
)
def ingest_consolidated(request: ConsolidatedIngestRequest) -> JobStatus:
    as_of = parse_iso_date(request.as_of) if request.as_of else None

    def task() -> Any:
        with IngestionService(get_runtime()) as service:
            if request.identifiers:
                return service.ingest_ids(request.identifiers, as_of=as_of, force=request.force)
            return service.ingest_consolidated_catalog(
                from_date=request.from_date,
                to_date=request.to_date,
                query=request.query,
                limit=request.limit,
                as_of=as_of,
                force=request.force,
            )

    return jobs.submit("consolidated", task)


@app.post("/api/v1/ingest/local", dependencies=[Depends(require_admin_key)], status_code=202)
def ingest_local(request: LocalIngestRequest) -> JobStatus:
    path = _safe_local_path(request.path)

    def task() -> Any:
        with IngestionService(get_runtime()) as service:
            return service.ingest_local(
                path,
                recursive=request.recursive,
                force=request.force,
                allowed_root=settings.data_dir.resolve(),
            )

    return jobs.submit("local", task)


@app.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_api_key)])
def job_status(job_id: str) -> JobStatus:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
