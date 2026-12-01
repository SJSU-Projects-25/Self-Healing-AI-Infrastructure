from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from lens.api.app import authenticate_operator, authenticate_reader, get_store
from lens.contracts.health import HealthView
from lens.contracts.incidents import IncidentDetail, Incidents
from lens.contracts.investigation import Investigation
from lens.contracts.predictions import PredictionPage
from lens.contracts.queries import RunDetail, RunPage, SeriesResponse, TelemetryPage
from lens.storage import incident_queries, queries
from lens.storage.health import health_view
from lens.storage.ingestion import BatchStore, Publisher
from lens.storage.investigation import investigate
from lens.storage.predictions import prediction_page

Store = Annotated[BatchStore, Depends(get_store)]
Reader = Annotated[Publisher, Depends(authenticate_reader)]
RunID = Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[\w.:-]+$")]
Bound = Annotated[float, Query(ge=0, allow_inf_nan=False)]
Node = Annotated[str | None, Query(min_length=1, max_length=128, pattern=r"^[\w.:-]+$")]
GPU = Annotated[int | None, Query(ge=-1, le=2_147_483_647)]
Cursor = Annotated[str | None, Query(max_length=2048)]


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except queries.RunNotFound:
        raise HTTPException(404, "Run not found") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


def create_query_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["telemetry queries"])

    @router.get("/runs/{run_id}/incidents", response_model=Incidents)
    def incidents(
        run_id: RunID,
        reader: Reader,
        store: Store,
        start: Bound,
        end: Bound,
        node_id: Node = None,
        gpu_index: GPU = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        return _call(
            incident_queries.list_incidents,
            store.engine,
            reader.cluster_id,
            run_id,
            start=start,
            end=end,
            node_id=node_id,
            gpu_index=gpu_index,
            limit=limit,
        )

    @router.get("/runs/{run_id}/incidents/{incident_id}", response_model=IncidentDetail)
    def incident(run_id: RunID, incident_id: UUID, reader: Reader, store: Store):
        return _call(incident_queries.detail, store.engine, reader.cluster_id, run_id, incident_id)

    @router.post("/runs/{run_id}/incidents/{incident_id}/acknowledge")
    def acknowledge_incident(
        run_id: RunID,
        incident_id: UUID,
        store: Store,
        operator: Annotated[Publisher, Depends(authenticate_operator)],
    ):
        return _call(incident_queries.acknowledge, store.engine, operator, run_id, incident_id)

    @router.get("/runs/{run_id}/health", response_model=HealthView)
    def health(
        run_id: RunID,
        reader: Reader,
        store: Store,
        start: Bound,
        end: Bound,
        node_id: Node = None,
        gpu_index: GPU = None,
    ):
        return _call(
            health_view,
            store.engine,
            reader.cluster_id,
            run_id,
            start=start,
            end=end,
            node_id=node_id,
            gpu_index=gpu_index,
        )

    @router.get("/runs/{run_id}/predictions", response_model=PredictionPage)
    def predictions(
        run_id: RunID,
        reader: Reader,
        store: Store,
        start: Bound,
        end: Bound,
        limit: Annotated[int, Query(ge=1, le=2000)] = 100,
        node_id: Node = None,
        gpu_index: GPU = None,
        cursor: Cursor = None,
        model_version: Annotated[
            str | None, Query(min_length=1, max_length=128, pattern=r"^[\w.:-]+$")
        ] = None,
    ):
        return _call(
            prediction_page,
            store.engine,
            reader.cluster_id,
            run_id,
            start=start,
            end=end,
            limit=limit,
            node_id=node_id,
            gpu_index=gpu_index,
            cursor=cursor,
            model_version=model_version,
        )

    @router.get("/runs", response_model=RunPage)
    def runs(
        reader: Reader,
        store: Store,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        cursor: Cursor = None,
    ):
        return _call(queries.list_runs, store.engine, reader.cluster_id, limit=limit, cursor=cursor)

    @router.get("/runs/{run_id}", response_model=RunDetail)
    def run(run_id: RunID, reader: Reader, store: Store):
        return _call(queries.get_run, store.engine, reader.cluster_id, run_id)

    @router.get("/runs/{run_id}/telemetry", response_model=TelemetryPage)
    def telemetry(
        run_id: RunID,
        reader: Reader,
        store: Store,
        start: Bound,
        end: Bound,
        limit: Annotated[int, Query(ge=1, le=2000)] = 500,
        node_id: Node = None,
        gpu_index: GPU = None,
        cursor: Cursor = None,
    ):
        return _call(
            queries.telemetry_page,
            store.engine,
            reader.cluster_id,
            run_id,
            start=start,
            end=end,
            limit=limit,
            node_id=node_id,
            gpu_index=gpu_index,
            cursor=cursor,
        )

    @router.get("/runs/{run_id}/series", response_model=SeriesResponse)
    def chart_series(
        run_id: RunID,
        reader: Reader,
        store: Store,
        start: Bound,
        end: Bound,
        max_points: Annotated[int, Query(ge=20, le=2000)] = 600,
        node_id: Node = None,
        gpu_index: GPU = None,
    ):
        return _call(
            queries.series,
            store.engine,
            reader.cluster_id,
            run_id,
            start=start,
            end=end,
            max_points=max_points,
            node_id=node_id,
            gpu_index=gpu_index,
        )

    @router.get("/runs/{run_id}/investigation", response_model=Investigation)
    def investigation(
        run_id: RunID,
        reader: Reader,
        store: Store,
        start: Bound,
        end: Bound,
        bins: Annotated[int, Query(ge=10, le=240)] = 120,
        node_id: Node = None,
        gpu_index: GPU = None,
    ):
        return _call(
            investigate,
            store.engine,
            reader.cluster_id,
            run_id,
            start=start,
            end=end,
            bins=bins,
            node_id=node_id,
            gpu_index=gpu_index,
        )

    return router
