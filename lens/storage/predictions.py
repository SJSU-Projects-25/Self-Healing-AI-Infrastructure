"""Bounded, scoped prediction reads with explicit unavailable and queue states."""

import time

from sqlalchemy import func, select, tuple_

from lens.contracts.predictions import Prediction, PredictionPage
from lens.storage.models import BatchRecord, InferenceModel, PredictionRecord, SampleRecord
from lens.storage.queries import (
    _decode_cursor,
    _encode_cursor,
    _filters,
    _fingerprint,
    _run,
    validate_window,
)


def prediction_page(
    engine,
    cluster_id,
    run_id,
    *,
    start,
    end,
    node_id=None,
    gpu_index=None,
    limit=100,
    cursor=None,
    model_version=None,
):
    validate_window(start, end)
    table, models, batches = (
        PredictionRecord.__table__,
        InferenceModel.__table__,
        BatchRecord.__table__,
    )
    with engine.connect() as connection:
        run = _run(connection, cluster_id, run_id)
        selection = select(models)
        if model_version is not None:
            selection = selection.where(models.c.model_version == model_version)
        model = (
            connection.execute(
                selection.order_by(models.c.registered_at.desc(), models.c.model_version).limit(1)
            )
            .mappings()
            .one_or_none()
        )
        if model_version is not None and model is None:
            raise ValueError("Unknown serving model version")
        version = model["model_version"] if model else None
        fingerprint = _fingerprint(
            "predictions", str(run["id"]), start, end, node_id, gpu_index, version
        )
        snapshot = connection.scalar(
            select(func.coalesce(func.max(table.c.ingest_order), 0)).where(
                table.c.run_pk == run["id"], table.c.model_version == version
            )
        )
        position = None
        if cursor:
            values = _decode_cursor(cursor, fingerprint)
            saved = values.get("snapshot")
            position = values.get("after")
            if (
                type(saved) is not int
                or not 0 <= saved <= snapshot
                or not isinstance(position, list)
                or len(position) != 2
                or type(position[0]) not in (int, float)
                or not start <= position[0] < end
                or not isinstance(position[1], str)
                or len(position[1]) > 128
            ):
                raise ValueError("Invalid prediction cursor")
            snapshot = saved
        filters = [
            table.c.run_pk == run["id"],
            table.c.model_version == version,
            table.c.measured_at >= start,
            table.c.measured_at < end,
            table.c.ingest_order <= snapshot,
        ]
        if node_id is not None:
            filters.append(table.c.node_id == node_id)
        if gpu_index is not None:
            filters.append(table.c.gpu_index == gpu_index)
        query = select(table).where(*filters)
        if position:
            query = query.where(tuple_(table.c.measured_at, table.c.sample_id) < tuple_(*position))
        rows = (
            connection.execute(
                query.order_by(table.c.measured_at.desc(), table.c.sample_id.desc()).limit(
                    limit + 1
                )
            )
            .mappings()
            .all()
        )
        counts = (
            connection.execute(
                select(table.c.status, table.c.predicted_state, func.count().label("n"))
                .where(*filters)
                .group_by(table.c.status, table.c.predicted_state)
            )
            .mappings()
            .all()
        )
        sample_count = connection.scalar(
            select(func.count())
            .select_from(SampleRecord)
            .where(*_filters(run, start, end, node_id, gpu_index, run["last_ingest_order"]))
        )
        queue_rows = (
            connection.execute(
                select(
                    batches.c.processing_status,
                    func.count().label("n"),
                    func.min(batches.c.received_at).label("oldest"),
                )
                .where(batches.c.run_pk == run["id"])
                .group_by(batches.c.processing_status)
            )
            .mappings()
            .all()
        )
    next_cursor = None
    if len(rows) > limit:
        last = rows[limit - 1]
        next_cursor = _encode_cursor(
            {
                "query": fingerprint,
                "snapshot": snapshot,
                "after": [last["measured_at"], last["sample_id"]],
            }
        )
    statuses, states = {}, {}
    for row in counts:
        statuses[row["status"]] = statuses.get(row["status"], 0) + row["n"]
        if row["predicted_state"] is not None:
            states[row["predicted_state"]] = states.get(row["predicted_state"], 0) + row["n"]
    now = time.time()
    queue = {
        "pending": 0,
        "processing": 0,
        "failed": 0,
        "completed": 0,
        "oldest_pending_seconds": None,
    }
    for row in queue_rows:
        queue[row["processing_status"]] = row["n"]
        if row["processing_status"] in ("pending", "processing"):
            age = max(0.0, now - row["oldest"].timestamp())
            queue["oldest_pending_seconds"] = max(queue["oldest_pending_seconds"] or 0, age)
    return PredictionPage(
        server_time=now,
        run_id=run_id,
        start=start,
        end=end,
        snapshot=snapshot,
        model={
            "model_version": model["model_version"],
            "feature_version": model["feature_version"],
            "manifest_hash": model["manifest_hash"],
            "stage": model["manifest"]["stage"],
            "allreduce_pause_threshold": model["manifest"]["allreduce_pause_threshold"],
        }
        if model
        else None,
        summary={
            "sample_count": sample_count,
            "processed_count": sum(statuses.values()),
            "statuses": statuses,
            "states": states,
        },
        queue=queue,
        items=[
            Prediction(
                **{
                    key: row[key].timestamp() if key == "processed_at" else row[key]
                    for key in Prediction.model_fields
                }
            )
            for row in rows[:limit]
        ],
        next_cursor=next_cursor,
    )
