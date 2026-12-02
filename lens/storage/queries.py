"""Indexed, scoped reads with stable cursors and server-side downsampling."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from datetime import datetime
from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy import Integer, case, cast, func, select, tuple_

from lens.contracts.queries import RunDetail, RunInfo, RunPage, SeriesResponse, TelemetryPage
from lens.contracts.telemetry import Identifier, TelemetrySample, parse_json_object
from lens.storage.models import Run, SampleRecord

DISPLAY_METRICS = (
    "gpu_util_pct",
    "gpu_mem_used_mb",
    "ib_port_xmit_wait_delta",
    "ddp_step_time_ms",
    "ib_port_xmit_data_delta",
)
STALE_SECONDS = 15.0


class RunNotFound(LookupError):
    pass


def freshness(timestamp: float | None, mode: str, now: float) -> str:
    if timestamp is None:
        return "missing"
    if mode == "replay":
        return "replay"
    if timestamp > now + 5:
        return "clock_skew"
    return "fresh" if now - timestamp <= STALE_SECONDS else "stale"


def _run_info(row, now: float) -> RunInfo:
    progress = {(item["node_id"], item["gpu_index"]): item for item in row["source_progress"]}
    sources = []
    for source in row["expected_sources"]:
        saved = progress.get((source["node_id"], source["gpu_index"]), {})
        latest = saved.get("last_measurement_at")
        sources.append(
            {
                **source,
                "sample_count": saved.get("sample_count", 0),
                "last_measurement_at": latest,
                "data_status": freshness(latest, row["mode"], now),
            }
        )
    statuses = {source["data_status"] for source in sources}
    overall = freshness(row["last_measurement_at"], row["mode"], now)
    for degraded in ("stale", "missing", "clock_skew"):
        if degraded in statuses:
            overall = degraded
    return RunInfo(
        collection_state=row["collection_state"],
        collection_ended_at=row["collection_ended_at"].timestamp()
        if row["collection_ended_at"]
        else None,
        compacted_before=row["compacted_before"],
        progress_count=row["progress_count"],
        training_sources=row["training_sources"],
        **{
            key: row[key]
            for key in (
                "cluster_id",
                "run_id",
                "job_id",
                "mode",
                "first_measurement_at",
                "last_measurement_at",
                "sample_count",
                "batch_count",
            )
        },
        created_at=row["created_at"].timestamp(),
        last_received_at=row["last_received_at"].timestamp(),
        data_status=overall,
        sources=sources,
    )


def _fingerprint(*values) -> str:
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _encode_cursor(data: dict) -> str:
    return base64.urlsafe_b64encode(
        json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    ).decode()


def _decode_cursor(value: str, fingerprint: str) -> dict:
    try:
        if len(value) > 2048:
            raise ValueError("Cursor is too long")
        decoded = base64.b64decode(value.encode("ascii"), altchars=b"-_", validate=True)
        data = parse_json_object(decoded)
        if data.get("query") != fingerprint:
            raise ValueError("Cursor belongs to another query")
        return data
    except (ValueError, UnicodeError) as error:
        raise ValueError("Invalid cursor for this query") from error


def validate_window(start: float, end: float) -> None:
    if not math.isfinite(start) or not math.isfinite(end) or start < 0:
        raise ValueError("Time bounds must be finite UTC epoch seconds")
    if not 0.001 <= end - start <= 86_400:
        raise ValueError("Select a time window between one millisecond and 24 hours")


def _run(connection, cluster_id: str, run_id: str):
    table = Run.__table__
    row = (
        connection.execute(
            select(table).where(table.c.cluster_id == cluster_id, table.c.run_id == run_id)
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise RunNotFound("Run not found")
    return row


def list_runs(engine, cluster_id: str, *, limit: int = 50, cursor: str | None = None) -> RunPage:
    table = Run.__table__
    fingerprint = _fingerprint("runs", cluster_id)
    statement = select(table).where(table.c.cluster_id == cluster_id)
    if cursor:
        data = _decode_cursor(cursor, fingerprint)
        try:
            if not isinstance(data.get("id"), str) or not isinstance(data.get("created_at"), str):
                raise ValueError("Invalid cursor values")
            created = datetime.fromisoformat(data["created_at"])
            identifier = UUID(data["id"])
            if created.tzinfo is None:
                raise ValueError("Cursor time must be timezone-aware")
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError("Invalid run cursor") from error
        statement = statement.where(
            tuple_(table.c.created_at, table.c.id) < tuple_(created, identifier)
        )
    with engine.connect() as connection:
        rows = (
            connection.execute(
                statement.order_by(table.c.created_at.desc(), table.c.id.desc()).limit(limit + 1)
            )
            .mappings()
            .all()
        )
    next_cursor = None
    if len(rows) > limit:
        tail = rows[limit - 1]
        next_cursor = _encode_cursor(
            {
                "query": fingerprint,
                "created_at": tail["created_at"].isoformat(),
                "id": str(tail["id"]),
            }
        )
    now = time.time()
    return RunPage(
        server_time=now,
        items=[_run_info(row, now) for row in rows[:limit]],
        next_cursor=next_cursor,
    )


def get_run(engine, cluster_id: str, run_id: str) -> RunDetail:
    with engine.connect() as connection:
        row = _run(connection, cluster_id, run_id)
    now = time.time()
    return RunDetail(server_time=now, run=_run_info(row, now))


def _filters(run, start, end, node_id, gpu_index, snapshot):
    table = SampleRecord.__table__
    filters = [
        table.c.run_pk == run["id"],
        table.c.measured_at >= start,
        table.c.measured_at < end,
        table.c.ingest_order <= snapshot,
    ]
    if node_id is not None:
        filters.append(table.c.node_id == node_id)
    if gpu_index is not None:
        filters.append(table.c.gpu_index == gpu_index)
    return filters


def telemetry_page(
    engine, cluster_id, run_id, *, start, end, limit=500, node_id=None, gpu_index=None, cursor=None
) -> TelemetryPage:
    validate_window(start, end)
    table = SampleRecord.__table__
    with engine.connect() as connection:
        run = _run(connection, cluster_id, run_id)
        fingerprint = _fingerprint("samples", str(run["id"]), start, end, node_id, gpu_index)
        snapshot = run["last_ingest_order"]
        position = None
        if cursor:
            data = _decode_cursor(cursor, fingerprint)
            snapshot = data.get("snapshot")
            position = data.get("after")
            if type(snapshot) is not int or not 0 <= snapshot <= run["last_ingest_order"]:
                raise ValueError("Invalid snapshot cursor")
            if (
                not isinstance(position, list)
                or len(position) != 2
                or type(position[0]) not in (int, float)
                or not 0 <= position[0] <= 1e308
                or not start <= position[0] < end
                or not isinstance(position[1], str)
                or len(position[1]) > 128
            ):
                raise ValueError("Invalid sample cursor")
            try:
                TypeAdapter(Identifier).validate_python(position[1])
            except ValueError:
                raise ValueError("Invalid sample cursor") from None
        statement = select(table).where(*_filters(run, start, end, node_id, gpu_index, snapshot))
        if position:
            statement = statement.where(
                tuple_(table.c.measured_at, table.c.sample_id) > tuple_(*position)
            )
        rows = (
            connection.execute(
                statement.order_by(table.c.measured_at, table.c.sample_id).limit(limit + 1)
            )
            .mappings()
            .all()
        )
    next_cursor = None
    if len(rows) > limit:
        tail = rows[limit - 1]
        next_cursor = _encode_cursor(
            {
                "query": fingerprint,
                "snapshot": snapshot,
                "after": [tail["measured_at"], tail["sample_id"]],
            }
        )
    items = []
    for row in rows[:limit]:
        values = {key: row[key] for key in TelemetrySample.model_fields if key != "timestamp"}
        items.append(TelemetrySample(**values, timestamp=row["measured_at"]))
    return TelemetryPage(
        run_id=run_id, start=start, end=end, snapshot=snapshot, items=items, next_cursor=next_cursor
    )


def _view_value(name):
    table = SampleRecord.__table__
    quality = table.c.quality[name].astext
    allowed = quality.is_(None)
    if name == "ddp_step_time_ms":
        allowed = allowed | (quality == "legacy_alignment_unknown")
    return case((allowed, table.c[name]), else_=None)


def _metric_aggregates():
    return [
        expression
        for name in DISPLAY_METRICS
        for expression in (
            func.avg(_view_value(name)).label(name + "_mean"),
            func.min(_view_value(name)).label(name + "_min"),
            func.max(_view_value(name)).label(name + "_max"),
            func.count(_view_value(name)).label(name + "_count"),
        )
    ]


def _metrics(row):
    return {
        name: {stat: row[name + "_" + stat] for stat in ("mean", "min", "max", "count")}
        for name in DISPLAY_METRICS
    }


def series(
    engine, cluster_id, run_id, *, start, end, max_points=600, node_id=None, gpu_index=None
) -> SeriesResponse:
    validate_window(start, end)
    table = SampleRecord.__table__
    with engine.connect() as connection:
        run = _run(connection, cluster_id, run_id)
        sources = [
            source
            for source in run["expected_sources"]
            if (node_id is None or source["node_id"] == node_id)
            and (gpu_index is None or source["gpu_index"] == gpu_index)
        ]
        source_count = max(1, len(sources))
        if max_points < source_count:
            raise ValueError("Select fewer sources or increase max_points")
        buckets = max_points // source_count
        width = (end - start) / buckets
        bucket = cast(
            func.least(
                buckets - 1, func.greatest(0, func.floor((table.c.measured_at - start) / width))
            ),
            Integer,
        )
        filters = _filters(run, start, end, node_id, gpu_index, run["last_ingest_order"])
        grouped = (
            connection.execute(
                select(
                    bucket.label("bucket"),
                    table.c.node_id,
                    table.c.gpu_index,
                    func.count().label("sample_count"),
                    *_metric_aggregates(),
                )
                .where(*filters)
                .group_by(bucket, table.c.node_id, table.c.gpu_index)
                .order_by(bucket, table.c.node_id, table.c.gpu_index)
            )
            .mappings()
            .all()
        )
        stats = (
            connection.execute(
                select(
                    func.count().label("sample_count"),
                    func.coalesce(func.sum(case((table.c.quality != {}, 1), else_=0)), 0).label(
                        "flagged_sample_count"
                    ),
                    func.coalesce(
                        func.sum(
                            case(
                                (
                                    table.c.quality["ddp_step_time_ms"].astext
                                    == "legacy_alignment_unknown",
                                    1,
                                ),
                                else_=0,
                            )
                        ),
                        0,
                    ).label("legacy_step_alignment_count"),
                    func.percentile_cont(0.95)
                    .within_group(_view_value("ddp_step_time_ms"))
                    .label("step_p95_ms"),
                    *_metric_aggregates(),
                ).where(*filters)
            )
            .mappings()
            .one()
        )
    points = [
        {
            "timestamp": start + (row["bucket"] + 0.5) * width,
            "node_id": row["node_id"],
            "gpu_index": row["gpu_index"],
            "sample_count": row["sample_count"],
            "metrics": _metrics(row),
        }
        for row in grouped
    ]
    return SeriesResponse(
        run_id=run_id,
        start=start,
        end=end,
        snapshot=run["last_ingest_order"],
        bucket_seconds=width,
        max_points=max_points,
        points=points,
        stats={
            **{
                key: stats[key]
                for key in (
                    "sample_count",
                    "flagged_sample_count",
                    "legacy_step_alignment_count",
                    "step_p95_ms",
                )
            },
            "metrics": _metrics(stats),
        },
    )
