"""Cluster-scoped durable incident reads and operator-only acknowledgement."""

import time
from datetime import UTC, datetime

from sqlalchemy import func, or_, select, update

from lens.contracts.incidents import Incident, IncidentDetail, Incidents
from lens.storage.incidents import POLICY, event
from lens.storage.models import IncidentCursor, IncidentEvent, IncidentRecord, PredictionRecord
from lens.storage.queries import RunNotFound, _run, validate_window


def wire(row):
    return Incident(
        **{
            key: (row[key].timestamp() if row[key] else None)
            if key == "acknowledged_at"
            else row[key]
            for key in Incident.model_fields
        }
    )


def list_incidents(
    engine, cluster_id, run_id, *, start, end, node_id=None, gpu_index=None, limit=50
):
    validate_window(start, end)
    table = IncidentRecord.__table__
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        run = _run(connection, cluster_id, run_id)
        filters = [
            table.c.run_pk == run["id"],
            table.c.first_at < end,
            or_(table.c.last_at >= start, table.c.status.in_(["suspected", "confirmed", "stale"])),
        ]
        if node_id is not None:
            filters.append(table.c.node_id == node_id)
        if gpu_index is not None:
            filters.append(table.c.gpu_index == gpu_index)
        counts = dict(
            connection.execute(
                select(table.c.status, func.count()).where(*filters).group_by(table.c.status)
            ).all()
        )
        rows = (
            connection.execute(
                select(table)
                .where(*filters)
                .order_by(table.c.first_at.desc(), table.c.id)
                .limit(limit)
            )
            .mappings()
            .all()
        )
        p, c = PredictionRecord.__table__, IncidentCursor.__table__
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
            .where(p.c.run_pk == run["id"], p.c.ingest_order > func.coalesce(cursor, 0))
        )
    return Incidents(
        run_id=run_id,
        mode=run["mode"],
        server_time=time.time(),
        start=start,
        end=end,
        items=[wire(row) for row in rows],
        counts=counts,
        total=sum(counts.values()),
        truncated=sum(counts.values()) > len(rows),
        pending_predictions=pending,
        policy_version=POLICY,
    )


def detail(engine, cluster_id, run_id, incident_id):
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        run = _run(connection, cluster_id, run_id)
        row = (
            connection.execute(
                select(IncidentRecord.__table__).where(
                    IncidentRecord.run_pk == run["id"], IncidentRecord.id == incident_id
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise RunNotFound()
        total = connection.scalar(
            select(func.count())
            .select_from(IncidentEvent)
            .where(IncidentEvent.incident_id == incident_id)
        )
        events = (
            connection.execute(
                select(IncidentEvent.__table__)
                .where(IncidentEvent.incident_id == incident_id)
                .order_by(IncidentEvent.sequence.desc())
                .limit(100)
            )
            .mappings()
            .all()
        )
    return IncidentDetail(
        incident=wire(row),
        event_count=total,
        events_truncated=total > len(events),
        events=[
            dict(
                id=r["id"],
                kind=r["kind"],
                measured_at=r["measured_at"],
                recorded_at=r["recorded_at"].timestamp(),
                detail=r["detail"],
            )
            for r in events
        ],
    )


def acknowledge(engine, operator, run_id, incident_id):
    with engine.begin() as connection:
        run = _run(connection, operator.cluster_id, run_id)
        row = (
            connection.execute(
                select(IncidentRecord.__table__)
                .where(IncidentRecord.run_pk == run["id"], IncidentRecord.id == incident_id)
                .with_for_update()
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise RunNotFound()
        if row["acknowledged_at"] is None:
            connection.execute(
                update(IncidentRecord)
                .where(IncidentRecord.id == incident_id)
                .values(acknowledged_at=datetime.now(UTC), acknowledged_by=operator.id)
            )
            event(connection, row, "acknowledged", row["last_at"], "operator_acknowledged")
    return {"id": str(incident_id), "acknowledged": True}
