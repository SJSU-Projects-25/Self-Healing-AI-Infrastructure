from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.exc import SQLAlchemyError

from lens.api.requests import BoundedJSONRoute
from lens.contracts import Batch, BatchReceipt
from lens.contracts.scheduler import SchedulerSnapshot
from lens.settings import Settings
from lens.storage.database import make_engine
from lens.storage.ingestion import BatchStore, IngestionConflict, Publisher

logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


def get_store(request: Request) -> BatchStore:
    return request.app.state.store


def authenticate(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    store: Annotated[BatchStore, Depends(get_store)],
) -> Publisher:
    return _authenticate(credentials, store, "publish")


def authenticate_reader(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    store: Annotated[BatchStore, Depends(get_store)],
) -> Publisher:
    return _authenticate(credentials, store, "read")


def authenticate_operator(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    store: Annotated[BatchStore, Depends(get_store)],
) -> Publisher:
    return _authenticate(credentials, store, "operate")


def _authenticate(credentials, store, permission):
    token = credentials.credentials if credentials else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise HTTPException(401, "Invalid API credentials", headers={"WWW-Authenticate": "Bearer"})
    publisher = store.authenticate(token, permission)
    if publisher is None:
        raise HTTPException(401, "Invalid API credentials", headers={"WWW-Authenticate": "Bearer"})
    return publisher


def create_app(settings: Settings | None = None) -> FastAPI:
    engine = make_engine(settings or Settings.from_env())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="LENS telemetry API", version="0.1.0", lifespan=lifespan)
    app.state.store = BatchStore(engine)

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, error: SQLAlchemyError):
        # Do not echo connection strings, bound SQL values, or submitted payloads.
        logger.warning("Database operation failed", extra={"path": request.url.path})
        return JSONResponse(
            status_code=503,
            content={"detail": "Database unavailable or schema not ready"},
            headers={"Retry-After": "5"},
        )

    @app.exception_handler(IngestionConflict)
    async def conflict(request: Request, error: IngestionConflict):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(RequestValidationError)
    async def invalid_payload(request: Request, error: RequestValidationError):
        details = [
            {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready(store: Annotated[BatchStore, Depends(get_store)]):
        if not store.ready():
            raise HTTPException(503, "Database schema not ready", headers={"Retry-After": "5"})
        return {"status": "ready"}

    router = APIRouter(route_class=BoundedJSONRoute)

    @router.post(
        "/api/v1/batches",
        response_model=BatchReceipt,
        status_code=202,
        responses={
            200: {"model": BatchReceipt, "description": "Identical batch already persisted"},
            409: {"description": "Conflicting batch or run identity"},
            413: {"description": "Batch exceeds the request size limit"},
            503: {"description": "Database unavailable; retry delivery"},
        },
    )
    def accept_batch(
        batch: Batch,
        publisher: Annotated[Publisher, Depends(authenticate)],
        store: Annotated[BatchStore, Depends(get_store)],
    ):
        if publisher.cluster_id != batch.cluster_id:
            raise HTTPException(403, "Publisher is not authorized for this cluster")
        receipt = store.accept(batch, publisher)
        return JSONResponse(
            status_code=202 if receipt.status == "accepted" else 200,
            content=receipt.model_dump(mode="json"),
        )

    from lens.storage.scheduler import accept as accept_scheduler

    @router.post("/api/v1/scheduler")
    def scheduler_snapshot(
        snapshot: SchedulerSnapshot,
        publisher: Annotated[Publisher, Depends(authenticate)],
        store: Annotated[BatchStore, Depends(get_store)],
    ):
        if snapshot.cluster_id != publisher.cluster_id:
            raise HTTPException(403, "Publisher is not authorized for this cluster")
        try:
            return accept_scheduler(store.engine, publisher, snapshot)
        except ValueError as error:
            if isinstance(error, IngestionConflict):
                raise
            raise HTTPException(422, str(error)) from None

    app.include_router(router)
    from lens.api.queries import create_query_router

    app.include_router(create_query_router())
    return app
