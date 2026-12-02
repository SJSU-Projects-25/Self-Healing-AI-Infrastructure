"""Compact processed ordinary data; preserve critical measurements and incident context."""

import math
import time
from datetime import UTC, datetime

from sqlalchemy import and_, case, delete, exists, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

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
from lens.storage.queries import _view_value

BUCKET_SECONDS = 300
RAW_SECONDS = 86400
CONTEXT_SECONDS = 300
s, t, p, b, c = (
    model.__table__
    for model in (SampleRecord, TrainingStepRecord, PredictionRecord, BatchRecord, IncidentCursor)
)
interval = case((s.c.polling_interval_actual > 0, s.c.polling_interval_actual), else_=None)
capacity = s.c.gpu_context["memory_total_mib"].as_float()
METRIC_VALUES = {
    "gpu_util_pct": _view_value("gpu_util_pct"),
    "gpu_mem_used_mb": _view_value("gpu_mem_used_mb"),
    "gpu_memory_pct": case(
        (
            and_(capacity > 0, s.c.gpu_context["memory_quality"].astext.is_(None)),
            _view_value("gpu_mem_used_mb") / capacity * 100,
        ),
        else_=None,
    ),
    "packet_rate": _view_value("ib_port_xmit_packets_delta") / interval,
    "wait_rate": _view_value("ib_port_xmit_wait_delta") / interval,
}
METRIC_COLUMNS = [
    expression
    for name, value in METRIC_VALUES.items()
    for expression in (
        func.count(value).label(name + "_count"),
        func.sum(value).label(name + "_sum"),
        func.min(value).label(name + "_min"),
        func.max(value).label(name + "_max"),
    )
]
valid_duration = case((t.c.quality == "valid", t.c.duration_ms), else_=None)
TRAINING_COLUMNS = [
    func.count().label("observations"),
    func.count(valid_duration).label("valid_count"),
    func.count().filter(t.c.quality == "warmup").label("warmup_count"),
    func.count().filter(t.c.quality == "clock_adjusted").label("clock_adjusted_count"),
    func.sum(valid_duration).label("sum_ms"),
    func.min(valid_duration).label("min_ms"),
    func.max(valid_duration).label("max_ms"),
    func.sum(case((t.c.quality == "valid", t.c.items_processed), else_=None)).label(
        "items_processed"
    ),
    func.min(t.c.completed_at).label("first_at"),
    func.max(t.c.completed_at).label("last_at"),
]


def metric_statistics(row):
    return {
        name: {stat: row[name + "_" + stat] for stat in ("count", "sum", "min", "max")}
        for name in METRIC_VALUES
    }


class RetentionProcessor:
    def __init__(self, engine):
        self.engine = engine

    def process_once(self, *, now=None):
        now = time.time() if now is None else now
        cutoff = math.floor((now - RAW_SECONDS - CONTEXT_SECONDS) / BUCKET_SECONDS) * BUCKET_SECONDS
        r = Run.__table__
        ceiling = func.least(
            cutoff, (func.floor(r.c.last_measurement_at / BUCKET_SECONDS) + 1) * BUCKET_SECONDS
        )
        candidates = (
            select(r)
            .where(
                r.c.first_measurement_at < cutoff,
                or_(r.c.compacted_before.is_(None), r.c.compacted_before < ceiling),
                or_(r.c.inference_lease_until.is_(None), r.c.inference_lease_until <= func.now()),
            )
            .order_by(func.coalesce(r.c.compacted_before, r.c.first_measurement_at))
            .limit(50)
            .with_for_update(skip_locked=True)
        )
        with self.engine.begin() as connection:
            for run in connection.execute(candidates).mappings():
                start = run["compacted_before"]
                if start is None:
                    start = (
                        math.floor(run["first_measurement_at"] / BUCKET_SECONDS) * BUCKET_SECONDS
                    )
                end = min(start + BUCKET_SECONDS, cutoff)
                if end <= start or not self._ready(connection, run, end, now):
                    continue
                self._compact(connection, run, start, end)
                return True
        return False

    def _ready(self, connection, run, end, now):
        # Lock incident checkpoints so their context reads cannot race raw retirement.
        expected = connection.scalar(
            select(func.count()).select_from(c).where(c.c.run_pk == run["id"])
        )
        cursors = connection.execute(
            select(c).where(c.c.run_pk == run["id"]).with_for_update(skip_locked=True)
        ).all()
        if len(cursors) != expected:
            return False
        cursor = (
            select(c.c.last_ingest_order)
            .where(
                c.c.run_pk == p.c.run_pk,
                c.c.model_version == p.c.model_version,
                c.c.policy_version == POLICY,
            )
            .scalar_subquery()
        )
        unprocessed_predictions = exists(
            select(p.c.sample_id).where(
                p.c.run_pk == run["id"],
                p.c.measured_at < end + CONTEXT_SECONDS,
                p.c.ingest_order > func.coalesce(cursor, 0),
            )
        )
        recent = b.c.received_at > datetime.fromtimestamp(now - RAW_SECONDS, UTC)
        has_prediction = exists(
            select(p.c.sample_id)
            .where(
                p.c.run_pk == s.c.run_pk,
                p.c.sample_id == s.c.sample_id,
                p.c.model_version == b.c.processing_model_version,
            )
            .correlate(s, b)
        )
        unprocessed_samples = exists(
            select(s.c.sample_id)
            .join(b, b.c.id == s.c.first_batch_id)
            .where(
                s.c.run_pk == run["id"],
                s.c.measured_at < end + CONTEXT_SECONDS,
                or_(b.c.processing_status != "completed", recent, ~has_prediction),
            )
        )
        unprocessed_steps = exists(
            select(t.c.event_id)
            .join(b, b.c.id == t.c.first_batch_id)
            .where(
                t.c.run_pk == run["id"],
                t.c.completed_at < end + CONTEXT_SECONDS,
                or_(b.c.processing_status != "completed", recent),
            )
        )
        return not connection.scalar(
            select(or_(unprocessed_predictions, unprocessed_samples, unprocessed_steps))
        )

    def _compact(self, connection, run, start, end):
        run_pk = run["id"]
        filters = [s.c.run_pk == run_pk, s.c.measured_at >= start, s.c.measured_at < end]
        metric_rows = (
            connection.execute(
                select(
                    s.c.node_id,
                    s.c.gpu_index,
                    func.count().label("observations"),
                    func.min(s.c.measured_at).label("first_at"),
                    func.max(s.c.measured_at).label("last_at"),
                    *METRIC_COLUMNS,
                )
                .where(*filters)
                .group_by(s.c.node_id, s.c.gpu_index)
            )
            .mappings()
            .all()
        )
        predictions = {}
        grouped = connection.execute(
            select(
                p.c.node_id,
                p.c.gpu_index,
                p.c.model_version,
                p.c.status,
                p.c.predicted_state,
                func.count().label("n"),
            )
            .where(p.c.run_pk == run_pk, p.c.measured_at >= start, p.c.measured_at < end)
            .group_by(
                p.c.node_id, p.c.gpu_index, p.c.model_version, p.c.status, p.c.predicted_state
            )
        ).mappings()
        for row in grouped:
            version = predictions.setdefault((row["node_id"], row["gpu_index"]), {}).setdefault(
                row["model_version"], {"statuses": {}, "states": {}}
            )
            version["statuses"][row["status"]] = (
                version["statuses"].get(row["status"], 0) + row["n"]
            )
            if row["predicted_state"]:
                version["states"][row["predicted_state"]] = (
                    version["states"].get(row["predicted_state"], 0) + row["n"]
                )
        for row in metric_rows:
            connection.execute(
                insert(MetricRollup).values(
                    run_pk=run_pk,
                    node_id=row["node_id"],
                    gpu_index=row["gpu_index"],
                    bucket_start=start,
                    observations=row["observations"],
                    first_at=row["first_at"],
                    last_at=row["last_at"],
                    metrics=metric_statistics(row),
                    predictions=predictions.get((row["node_id"], row["gpu_index"]), {}),
                )
            )
        groups = [t.c.node_id, t.c.training_session_id, t.c.rank]
        steps = connection.execute(
            select(*groups, *TRAINING_COLUMNS)
            .where(
                t.c.run_pk == run_pk,
                t.c.completed_at >= start,
                t.c.completed_at < end,
            )
            .group_by(*groups)
        ).mappings()
        for row in steps:
            connection.execute(
                insert(TrainingRollup).values(run_pk=run_pk, bucket_start=start, **dict(row))
            )
        label2 = connection.scalar(
            select(
                exists(
                    select(p.c.sample_id).where(
                        p.c.run_pk == run_pk,
                        p.c.predicted_state == "ib_contention",
                        p.c.measured_at >= start - CONTEXT_SECONDS,
                        p.c.measured_at < end + CONTEXT_SECONDS,
                    )
                )
            )
        )
        incident = connection.scalar(
            select(
                exists(
                    select(IncidentRecord.id).where(
                        IncidentRecord.run_pk == run_pk,
                        IncidentRecord.first_at < end + CONTEXT_SECONDS,
                        IncidentRecord.last_at >= start - CONTEXT_SECONDS,
                    )
                )
            )
        )
        protected = (
            label2
            or incident
            or connection.scalar(
                select(
                    exists(
                        select(EvidenceWindow.run_pk).where(
                            EvidenceWindow.run_pk == run_pk, EvidenceWindow.bucket_start == start
                        )
                    )
                )
            )
        )
        if protected:
            connection.execute(
                insert(EvidenceWindow)
                .values(
                    run_pk=run_pk,
                    bucket_start=start,
                    reasons={"label2_context": bool(label2), "incident_context": bool(incident)},
                )
                .on_conflict_do_nothing()
            )
        else:
            connection.execute(
                delete(p).where(
                    p.c.run_pk == run_pk, p.c.measured_at >= start, p.c.measured_at < end
                )
            )
            connection.execute(delete(s).where(*filters))
            connection.execute(
                delete(t).where(
                    t.c.run_pk == run_pk, t.c.completed_at >= start, t.c.completed_at < end
                )
            )
        # Keep immutable identity/hash receipts after redundant raw envelopes expire.
        connection.execute(
            update(b)
            .where(
                b.c.run_pk == run_pk,
                b.c.processing_status == "completed",
                b.c.compacted_at.is_(None),
                b.c.payload["window_end"].as_float() <= end,
                ~exists(select(s.c.sample_id).where(s.c.first_batch_id == b.c.id)),
                ~exists(select(t.c.event_id).where(t.c.first_batch_id == b.c.id)),
            )
            .values(payload={}, compacted_at=func.now())
        )
        connection.execute(update(Run).where(Run.id == run_pk).values(compacted_before=end))
