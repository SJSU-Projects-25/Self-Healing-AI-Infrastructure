"""Reader-scoped live coverage and bounded raw/summary history."""

import math
import time

from sqlalchemy import Integer, String, Uuid, column, func, or_, select, true, union_all, values

from lens.storage.incident_queries import wire
from lens.storage.incidents import POLICY
from lens.storage.models import (
    BatchRecord,
    EvidenceWindow,
    IncidentCursor,
    IncidentRecord,
    MetricRollup,
    PredictionRecord,
    Run,
    SampleRecord,
    TrainingRollup,
    TrainingStepRecord,
)
from lens.storage.queries import _run, _run_info, freshness
from lens.storage.retention import (
    METRIC_COLUMNS,
    TRAINING_COLUMNS,
    metric_statistics,
)


def overview(engine, cluster_id):
    now = time.time()
    r, s, p, b, i, c = (
        m.__table__
        for m in (Run, SampleRecord, PredictionRecord, BatchRecord, IncidentRecord, IncidentCursor)
    )
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        runs = (
            connection.execute(
                select(r)
                .where(r.c.cluster_id == cluster_id, r.c.mode == "live")
                .order_by(r.c.last_received_at.desc())
                .limit(51)
            )
            .mappings()
            .all()
        )
        selected = runs[:50]
        ids = [run["id"] for run in selected]
        # One indexed latest observation per declared source; cap the response explicitly.
        declarations = [(run, source) for run in selected for source in run["expected_sources"]]
        sources = []
        latest = {}
        if declarations:
            declared = (
                values(
                    column("run_pk", Uuid),
                    column("node_id", String),
                    column("gpu_index", Integer),
                    name="declared",
                )
                .data(
                    [
                        (run["id"], source["node_id"], source["gpu_index"])
                        for run, source in declarations[:256]
                    ]
                )
                .alias("declared")
            )
            sample_query = (
                select(
                    s.c.sample_id,
                    s.c.gpu_util_pct,
                    s.c.gpu_mem_used_mb,
                    s.c.gpu_context,
                    s.c.quality,
                )
                .where(
                    s.c.run_pk == declared.c.run_pk,
                    s.c.node_id == declared.c.node_id,
                    s.c.gpu_index == declared.c.gpu_index,
                )
                .order_by(s.c.measured_at.desc(), s.c.sample_id.desc())
                .limit(1)
                .lateral("sample")
            )
            prediction_query = (
                select(
                    p.c.status, p.c.predicted_state, p.c.reason, p.c.measured_at, p.c.model_version
                )
                .where(
                    p.c.run_pk == declared.c.run_pk,
                    p.c.node_id == declared.c.node_id,
                    p.c.gpu_index == declared.c.gpu_index,
                )
                .order_by(p.c.measured_at.desc(), p.c.processed_at.desc())
                .limit(1)
                .lateral("prediction")
            )
            rows = connection.execute(
                select(declared, sample_query, prediction_query).select_from(
                    declared.outerjoin(sample_query, true()).outerjoin(prediction_query, true())
                )
            ).mappings()
            latest = {(row["run_pk"], row["node_id"], row["gpu_index"]): row for row in rows}
        for run, source in declarations[:256]:
            sample = latest.get((run["id"], source["node_id"], source["gpu_index"]))
            prediction = (
                {
                    key: sample[key]
                    for key in (
                        "status",
                        "predicted_state",
                        "reason",
                        "measured_at",
                        "model_version",
                    )
                }
                if sample and sample["model_version"]
                else None
            )
            saved = next(
                (
                    x
                    for x in run["source_progress"]
                    if x["node_id"] == source["node_id"] and x["gpu_index"] == source["gpu_index"]
                ),
                {},
            )
            measured = saved.get("last_measurement_at")
            fresh = freshness(measured, "live", now)
            reporting = (
                fresh == "fresh"
                and run["collection_state"] not in ("stopped", "failed")
                and now - run["last_received_at"].timestamp() <= 15
            )
            sources.append(
                dict(
                    **source,
                    run_id=run["run_id"],
                    job_id=run["job_id"],
                    last_at=measured,
                    reporting=reporting,
                    data_status=fresh,
                    collection_state=run["collection_state"],
                    gpu_util_pct=sample["gpu_util_pct"]
                    if sample
                    and sample["quality"] is not None
                    and not sample["quality"].get("gpu_util_pct")
                    else None,
                    gpu_mem_used_mb=sample["gpu_mem_used_mb"]
                    if sample
                    and sample["quality"] is not None
                    and not sample["quality"].get("gpu_mem_used_mb")
                    else None,
                    gpu_context=sample["gpu_context"] if sample else None,
                    prediction=dict(prediction) if prediction else None,
                )
            )
        queue = dict(
            connection.execute(
                select(b.c.processing_status, func.count())
                .where(b.c.run_pk.in_(ids))
                .group_by(b.c.processing_status)
            ).all()
        )
        incident_filter = [
            r.c.cluster_id == cluster_id,
            r.c.mode == "live",
            or_(i.c.status.in_(["confirmed", "stale", "suspected"]), i.c.last_at >= now - 300),
        ]
        incident_rows = (
            connection.execute(
                select(i, r.c.run_id)
                .join(r, r.c.id == i.c.run_pk)
                .where(*incident_filter)
                .order_by(i.c.first_at.desc())
                .limit(51)
            )
            .mappings()
            .all()
        )
        incident_counts = dict(
            connection.execute(
                select(i.c.status, func.count())
                .join(r, r.c.id == i.c.run_pk)
                .where(*incident_filter)
                .group_by(i.c.status)
            ).all()
        )
        cursor = (
            select(c.c.last_ingest_order)
            .where(
                c.c.run_pk == p.c.run_pk,
                c.c.model_version == p.c.model_version,
                c.c.policy_version == POLICY,
            )
            .scalar_subquery()
        )
        pending = connection.scalar(
            select(func.count())
            .select_from(p)
            .join(r, r.c.id == p.c.run_pk)
            .where(
                r.c.cluster_id == cluster_id,
                r.c.mode == "live",
                p.c.ingest_order > func.coalesce(cursor, 0),
            )
        )
    return dict(
        cluster_id=cluster_id,
        server_time=now,
        runs=[_run_info(run, now).model_dump() for run in selected],
        sources=sources,
        queue={key: queue.get(key, 0) for key in ("pending", "processing", "completed", "failed")},
        truncated=len(runs) > 50 or len(declarations) > 256,
        incidents=dict(
            run_id="cluster",
            mode="live",
            server_time=now,
            items=[
                dict(**wire(row).model_dump(mode="json"), run_id=row["run_id"])
                for row in incident_rows[:50]
            ],
            counts=incident_counts,
            pending_predictions=pending,
            total=sum(incident_counts.values()),
            truncated=len(incident_rows) > 50,
        ),
    )


def history(engine, cluster_id, *, start, end, run_id=None, node_id=None):
    if (
        not math.isfinite(start)
        or not math.isfinite(end)
        or start < 0
        or not 0.001 <= end - start <= 31 * 86400
    ):
        raise ValueError("Select a finite time window up to 31 days")
    r, s, m, t, tr = (
        model.__table__
        for model in (Run, SampleRecord, MetricRollup, TrainingStepRecord, TrainingRollup)
    )
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        if run_id:
            _run(connection, cluster_id, run_id)
        run_filters = [r.c.cluster_id == cluster_id]
        run_filters.append(r.c.run_id == run_id if run_id else r.c.mode == "live")
        compacted = connection.scalar(select(func.max(r.c.compacted_before)).where(*run_filters))
        resolution = 300 if compacted is not None and start < compacted else 5
        start, end = (
            math.floor(start / resolution) * resolution,
            math.ceil(end / resolution) * resolution,
        )

        def bounds(table, column):
            return [
                *run_filters,
                column >= start,
                column < end,
                *([table.c.node_id == node_id] if node_id else []),
            ]

        raw_filters = bounds(s, s.c.measured_at) + [
            or_(r.c.compacted_before.is_(None), s.c.measured_at >= r.c.compacted_before)
        ]
        summary_filters = bounds(m, m.c.bucket_start) + [m.c.bucket_start < r.c.compacted_before]

        def identity(table):
            return [r.c.run_id, table.c.node_id, table.c.gpu_index]

        inventory = union_all(
            select(*identity(s)).join(r, r.c.id == s.c.run_pk).where(*raw_filters),
            select(*identity(m)).join(r, r.c.id == m.c.run_pk).where(*summary_filters),
        ).subquery()
        source_rows = connection.execute(
            select(inventory).distinct().order_by(*inventory.c).limit(33)
        ).all()
        sources = source_rows[:32]
        width = max(
            resolution,
            math.ceil((end - start) * max(1, len(sources)) / 2000 / resolution) * resolution,
        )

        def bucket(column):
            return func.floor((column - start) / width) * width + start

        raw_bucket = bucket(s.c.measured_at)
        raw = connection.execute(
            select(
                *identity(s),
                raw_bucket.label("timestamp"),
                func.count().label("observations"),
                *METRIC_COLUMNS,
            )
            .join(r, r.c.id == s.c.run_pk)
            .where(*raw_filters)
            .group_by(*identity(s), raw_bucket)
        ).mappings()
        points = {}
        allowed = set(sources)

        def merge(run, node, gpu, timestamp, observations, metrics):
            if (run, node, gpu) not in allowed:
                return
            key = (run, node, gpu, timestamp)
            point = points.setdefault(
                key,
                dict(
                    run_id=run,
                    node_id=node,
                    gpu_index=gpu,
                    timestamp=timestamp,
                    observations=0,
                    metrics={},
                ),
            )
            point["observations"] += observations
            for name, values in metrics.items():
                dest = point["metrics"].setdefault(name, dict(count=0, sum=0, min=None, max=None))
                dest["count"] += values["count"]
                dest["sum"] += values["sum"] or 0
                for stat, compare in (("min", min), ("max", max)):
                    if values[stat] is not None:
                        dest[stat] = (
                            values[stat]
                            if dest[stat] is None
                            else compare(dest[stat], values[stat])
                        )

        for row in raw:
            merge(
                row["run_id"],
                row["node_id"],
                row["gpu_index"],
                row["timestamp"],
                row["observations"],
                metric_statistics(row),
            )
        model_points = {}

        def merge_model(run, node, gpu, timestamp, version, counts):
            if (run, node, gpu) not in allowed:
                return
            key = (run, node, gpu, timestamp, version)
            dest = model_points.setdefault(
                key,
                dict(
                    run_id=run,
                    node_id=node,
                    gpu_index=gpu,
                    timestamp=timestamp,
                    model_version=version,
                    statuses={},
                    states={},
                ),
            )
            for category in ("statuses", "states"):
                for name, count in counts[category].items():
                    dest[category][name] = dest[category].get(name, 0) + count

        p = PredictionRecord.__table__
        prediction_bucket = bucket(p.c.measured_at)
        for row in connection.execute(
            select(
                r.c.run_id,
                p.c.node_id,
                p.c.gpu_index,
                prediction_bucket.label("timestamp"),
                p.c.model_version,
                p.c.status,
                p.c.predicted_state,
                func.count().label("count"),
            )
            .join(r, r.c.id == p.c.run_pk)
            .where(
                *bounds(p, p.c.measured_at),
                or_(r.c.compacted_before.is_(None), p.c.measured_at >= r.c.compacted_before),
            )
            .group_by(
                r.c.run_id,
                p.c.node_id,
                p.c.gpu_index,
                prediction_bucket,
                p.c.model_version,
                p.c.status,
                p.c.predicted_state,
            )
        ).mappings():
            merge_model(
                row["run_id"],
                row["node_id"],
                row["gpu_index"],
                row["timestamp"],
                row["model_version"],
                dict(
                    statuses={row["status"]: row["count"]},
                    states={row["predicted_state"]: row["count"]} if row["predicted_state"] else {},
                ),
            )
        summaries = connection.execute(
            select(m, r.c.run_id).join(r, r.c.id == m.c.run_pk).where(*summary_filters)
        ).mappings()
        for row in summaries:
            timestamp = math.floor((row["bucket_start"] - start) / width) * width + start
            merge(
                row["run_id"],
                row["node_id"],
                row["gpu_index"],
                timestamp,
                row["observations"],
                row["metrics"],
            )
            for version, counts in row["predictions"].items():
                merge_model(
                    row["run_id"], row["node_id"], row["gpu_index"], timestamp, version, counts
                )
        for point in points.values():
            for values in point["metrics"].values():
                values["mean"] = values["sum"] / values["count"] if values["count"] else None
        train_filters = bounds(t, t.c.completed_at) + [
            or_(r.c.compacted_before.is_(None), t.c.completed_at >= r.c.compacted_before)
        ]
        train_bucket = bucket(t.c.completed_at)
        groups = [r.c.run_id, t.c.node_id, train_bucket]
        training = {}

        def merge_training(run, node, timestamp, count, total, maximum):
            key = (run, node, timestamp)
            dest = training.setdefault(
                key,
                dict(run_id=run, node_id=node, timestamp=timestamp, count=0, sum_ms=0, max_ms=None),
            )
            dest["count"] += count
            dest["sum_ms"] += total or 0
            if maximum is not None:
                dest["max_ms"] = maximum if dest["max_ms"] is None else max(dest["max_ms"], maximum)

        for row in connection.execute(
            select(
                r.c.run_id,
                t.c.node_id,
                train_bucket.label("timestamp"),
                *TRAINING_COLUMNS,
            )
            .join(r, r.c.id == t.c.run_pk)
            .where(*train_filters)
            .group_by(*groups)
        ).mappings():
            merge_training(
                row["run_id"],
                row["node_id"],
                row["timestamp"],
                row["valid_count"],
                row["sum_ms"],
                row["max_ms"],
            )
        for row in connection.execute(
            select(tr, r.c.run_id)
            .join(r, r.c.id == tr.c.run_pk)
            .where(*bounds(tr, tr.c.bucket_start), tr.c.bucket_start < r.c.compacted_before)
        ).mappings():
            merge_training(
                row["run_id"],
                row["node_id"],
                math.floor((row["bucket_start"] - start) / width) * width + start,
                row["valid_count"],
                row["sum_ms"],
                row["max_ms"],
            )
        permitted_nodes = {(run, node) for run, node, gpu in sources}
        training_points = [
            dict(**row, mean_ms=row["sum_ms"] / row["count"] if row["count"] else None)
            for row in training.values()
            if (row["run_id"], row["node_id"]) in permitted_nodes
        ]
        evidence = (
            connection.execute(
                select(r.c.run_id, EvidenceWindow.bucket_start, EvidenceWindow.reasons)
                .join(r, r.c.id == EvidenceWindow.run_pk)
                .where(
                    *run_filters,
                    EvidenceWindow.bucket_start >= start,
                    EvidenceWindow.bucket_start < end,
                )
                .order_by(EvidenceWindow.bucket_start)
                .limit(201)
            )
            .mappings()
            .all()
        )
    return dict(
        start=start,
        end=end,
        bucket_seconds=width,
        sources=[dict(run_id=run, node_id=node, gpu_index=gpu) for run, node, gpu in sources],
        points=sorted(points.values(), key=lambda row: row["timestamp"]),
        training=training_points,
        model_points=list(model_points.values()),
        evidence=[dict(row) for row in evidence[:200]],
        truncated=len(source_rows) > 32 or len(evidence) > 200,
        retention=dict(raw_hours=24, summary_seconds=300, critical_expiry=None),
        note="Aligned statistics; gaps are unknown. Protected evidence retains original detail. Step mean/max, not an exact historical P95.",
    )
