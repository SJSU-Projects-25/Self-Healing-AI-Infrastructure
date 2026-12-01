"""Bounded SQL projections of classifications and sustained, contiguous evidence.

Segments stay within a collector session, model and source. Read-time detections
are deliberately scoped to the selected window, not durable incident transitions.
"""

import math
import time
from collections import defaultdict

from sqlalchemy import func, select, text

from lens.contracts.health import HealthView
from lens.storage.models import InferenceModel, PredictionRecord
from lens.storage.queries import _run, validate_window

# All values are bound parameters. No user text enters SQL identifiers or clauses.
_BASE = """
WITH selected AS (
 SELECT *, CASE WHEN status = 'predicted' THEN predicted_state ELSE status END AS state
 FROM predictions WHERE run_pk = :run AND model_version = :model
 AND ingest_order <= :snapshot AND measured_at >= :start AND measured_at < :end
 AND (CAST(:node AS varchar) IS NULL OR node_id = :node) AND (CAST(:gpu AS integer) IS NULL OR gpu_index = :gpu)
)
"""
_SEGMENTS = (
    _BASE
    + """
, previous AS (
 SELECT *, lag(state) OVER stream AS previous_state,
 lag(measured_at) OVER stream AS previous_at FROM selected
 WINDOW stream AS (PARTITION BY node_id, gpu_index, collector_session_id
 ORDER BY measured_at, sample_id)
), marked AS (
 SELECT *, CASE WHEN previous_state = state AND measured_at > previous_at
 AND measured_at - previous_at <= 1.5 THEN 0 ELSE 1 END AS boundary FROM previous
), numbered AS (
 SELECT *, sum(boundary) OVER (PARTITION BY node_id, gpu_index, collector_session_id
 ORDER BY measured_at, sample_id ROWS UNBOUNDED PRECEDING) AS segment FROM marked
), segments AS (
 SELECT node_id, gpu_index, collector_session_id, segment, state,
 min(measured_at) AS first_at, max(measured_at) AS last_at, count(*) AS observations,
 min(sample_id) FILTER (WHERE boundary = 1) AS first_sample,
 array_remove(array_agg(DISTINCT step_source), NULL) AS step_sources
 FROM numbered GROUP BY node_id, gpu_index, collector_session_id, segment, state
), following AS (
 SELECT *, lead(state) OVER stream AS next_state,
 lead(first_at) OVER stream AS next_first, lead(last_at) OVER stream AS next_last
 FROM segments WINDOW stream AS (PARTITION BY node_id, gpu_index, collector_session_id
 ORDER BY segment)
), sustained AS (
 SELECT *, count(*) OVER () AS total FROM following
 WHERE state IN ('ib_contention', 'allreduce_pause')
 AND observations >= 3 AND last_at - first_at >= 5
)
SELECT * FROM sustained ORDER BY first_at DESC, node_id, gpu_index, collector_session_id
LIMIT 100
"""
)


def health_view(engine, cluster_id, run_id, *, start, end, node_id=None, gpu_index=None):
    validate_window(start, end)
    now = time.time()
    # Keep timeline, detections and model selection on the same committed snapshot.
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        run = _run(connection, cluster_id, run_id)
        model = connection.scalar(
            select(InferenceModel.model_version)
            .order_by(InferenceModel.registered_at.desc(), InferenceModel.model_version)
            .limit(1)
        )
        snapshot = connection.scalar(
            select(func.coalesce(func.max(PredictionRecord.ingest_order), 0)).where(
                PredictionRecord.run_pk == run["id"], PredictionRecord.model_version == model
            )
        )
        sources = [
            source
            for source in run["expected_sources"]
            if (node_id is None or source["node_id"] == node_id)
            and (gpu_index is None or source["gpu_index"] == gpu_index)
        ]
        if len(sources) > 2000:
            raise ValueError("Select a node to view health for this allocation")
        count = min(
            120, max(1, 2000 // max(1, len(sources))), max(1, math.ceil((end - start) / 0.001))
        )
        width = (end - start) / count
        params = dict(
            run=run["id"],
            model=model,
            snapshot=snapshot,
            start=start,
            end=end,
            node=node_id,
            gpu=gpu_index,
            width=width,
        )
        rows = (
            connection.execute(
                text(
                    _BASE
                    + """
SELECT node_id, gpu_index, floor((measured_at - :start) / :width)::int AS bucket,
 state, count(*) AS n FROM selected GROUP BY node_id, gpu_index, bucket, state
ORDER BY node_id, gpu_index, bucket, state
"""
                ),
                params,
            )
            .mappings()
            .all()
        )
        segments = connection.execute(text(_SEGMENTS), params).mappings().all()
    buckets = defaultdict(dict)
    for row in rows:
        key = (row["node_id"], row["gpu_index"], min(count - 1, row["bucket"]))
        buckets[key][row["state"]] = row["n"]
    detections = []
    for row in segments:
        recovery, recovered_at = "not_observed", None
        if (
            row["next_state"] == "healthy"
            and 0 < row["next_first"] - row["last_at"] <= 1.5
            and row["next_last"] - row["next_first"] >= 5
        ):
            recovery, recovered_at = "observed", row["next_first"]
        elif (
            row["next_state"] is None and run["mode"] == "live" and 0 <= now - row["last_at"] <= 10
        ):
            recovery = "ongoing"
        detections.append(
            dict(
                id=f"{model}:{row['collector_session_id']}:{row['first_sample']}",
                node_id=row["node_id"],
                gpu_index=row["gpu_index"],
                state=row["state"],
                first_at=row["first_at"],
                last_at=row["last_at"],
                observations=row["observations"],
                recovery=recovery,
                recovered_at=recovered_at,
                step_sources=row["step_sources"],
            )
        )
    total = segments[0]["total"] if segments else 0
    return HealthView(
        run_id=run_id,
        mode=run["mode"],
        start=start,
        end=end,
        server_time=now,
        snapshot=snapshot,
        model_version=model,
        bucket_seconds=width,
        bucket_count=count,
        sources=sources,
        buckets=[
            dict(node_id=n, gpu_index=g, index=i, states=v) for (n, g, i), v in buckets.items()
        ],
        detections=detections,
        detection_count=total,
        detections_truncated=total > len(detections),
    )
