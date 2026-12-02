"""Persist distinct completed training steps and summarize only causal events."""

from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert

from lens.storage.errors import IngestionConflict
from lens.storage.models import TrainingStepRecord


def project_progress(connection, batch, run, batch_id):
    table = TrainingStepRecord.__table__
    incoming = {
        event.event_id: {
            **event.model_dump(mode="json"),
            "run_pk": run["id"],
            "first_batch_id": batch_id,
            "training_session_id": batch.training_session_id,
        }
        for event in batch.events
    }
    inserted = connection.execute(
        insert(table)
        .values(list(incoming.values()))
        .on_conflict_do_nothing()
        .returning(table.c.event_id, table.c.ingest_order)
    ).all()
    if len(inserted) != len(incoming):
        rows = (
            connection.execute(
                select(table).where(table.c.run_pk == run["id"], table.c.event_id.in_(incoming))
            )
            .mappings()
            .all()
        )
        if len(rows) != len(incoming):
            raise IngestionConflict("A completed rank/step already has another event ID")
        for row in rows:
            if any(
                row[key] != value
                for key, value in incoming[row["event_id"]].items()
                if key != "first_batch_id"
            ):
                raise IngestionConflict("Completed step identity already has different content")
    sources = {(s["training_session_id"], s["rank"]): s for s in run["training_sources"]}
    for source in batch.expected_ranks:
        key = batch.training_session_id, source.rank
        value = {**source.model_dump(), "training_session_id": batch.training_session_id}
        if key in sources and sources[key] != value:
            raise IngestionConflict("Training rank placement changed within a session")
        sources[key] = value
    if len(sources) > 256:
        raise IngestionConflict("A run may declare at most 256 training session/rank sources")
    first = min(event.completed_at for event in batch.events)
    last = max(event.completed_at for event in batch.events)
    return {
        "batch_count": run["batch_count"] + 1,
        "progress_count": run["progress_count"] + len(inserted),
        "last_progress_order": max([run["last_progress_order"], *(order for _, order in inserted)]),
        "training_sources": [sources[key] for key in sorted(sources)],
        "first_measurement_at": min(first, run["first_measurement_at"])
        if run["first_measurement_at"] is not None
        else first,
        "last_measurement_at": max(last, run["last_measurement_at"])
        if run["last_measurement_at"] is not None
        else last,
    }


def summarize_progress(connection, run, *, start, end, node_id=None, bins=120):
    table = TrainingStepRecord.__table__
    expected = [s for s in run["training_sources"] if node_id is None or s["node_id"] == node_id]
    width = max(1.0, (end - start) / min(bins, max(1, 2000 // max(1, len(expected)))))
    filters = [
        table.c.run_pk == run["id"],
        table.c.completed_at >= start,
        table.c.completed_at < end,
        table.c.ingest_order <= run["last_progress_order"],
    ]
    if node_id is not None:
        filters.append(table.c.node_id == node_id)
    valid = table.c.quality == "valid"
    duration = case((valid, table.c.duration_ms), else_=None)
    items = case((valid, table.c.items_processed), else_=None)
    columns = [table.c.training_session_id, table.c.rank, table.c.node_id]
    aggregates = [
        func.count().label("event_count"),
        func.count(duration).label("valid_count"),
        func.count(case((table.c.quality == "warmup", 1))).label("warmup_count"),
        func.count(case((table.c.quality == "clock_adjusted", 1))).label("clock_adjusted_count"),
        func.avg(duration).label("mean_ms"),
        func.percentile_cont(0.95).within_group(duration).label("p95_ms"),
        func.max(duration).label("max_ms"),
        func.sum(duration).label("measured_ms"),
        func.sum(items).label("items_processed"),
        func.array_agg(func.distinct(table.c.timing_method)).label("timing_methods"),
        func.min(table.c.completed_at).label("first_completed_at"),
        func.max(table.c.completed_at).label("last_completed_at"),
    ]
    rows = (
        connection.execute(
            select(*columns, *aggregates).where(*filters).group_by(*columns).order_by(*columns)
        )
        .mappings()
        .all()
    )
    ranks = []
    for row in rows:
        value = dict(row)
        value["items_per_measured_second"] = (
            row["items_processed"] * 1000 / row["measured_ms"] if row["measured_ms"] else None
        )
        ranks.append(value)
    bucket = func.floor((table.c.completed_at - start) / width)
    points = (
        connection.execute(
            select(
                *columns,
                bucket.label("bucket"),
                func.count(duration).label("valid_count"),
                func.avg(duration).label("mean_ms"),
                func.max(duration).label("max_ms"),
            )
            .where(*filters)
            .group_by(*columns, bucket)
            .order_by(bucket, *columns)
        )
        .mappings()
        .all()
    )
    observed = {(r["training_session_id"], r["rank"]) for r in ranks}
    stats = connection.execute(select(*aggregates).where(*filters)).mappings().one()
    return {
        "snapshot": run["last_progress_order"],
        "event_count": stats["event_count"],
        "valid_count": stats["valid_count"],
        "warmup_count": stats["warmup_count"],
        "clock_adjusted_count": stats["clock_adjusted_count"],
        "p95_ms": stats["p95_ms"],
        "bucket_seconds": width,
        "ranks": ranks,
        "points": [
            {
                **{k: v for k, v in point.items() if k != "bucket"},
                "timestamp": start + point["bucket"] * width,
            }
            for point in points
        ],
        "missing_ranks": [
            s for s in expected if (s["training_session_id"], s["rank"]) not in observed
        ],
    }
