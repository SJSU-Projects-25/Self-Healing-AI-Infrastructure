"""Transactional, checkpointed incident policy over immutable model outputs."""

import time
from datetime import timedelta
from uuid import NAMESPACE_URL, UUID, uuid5

from sqlalchemy import exists, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from lens.storage.models import (
    IncidentCursor,
    IncidentEvent,
    IncidentRecord,
    IncidentStream,
    PredictionRecord,
)

POLICY = "incident-v1"
DURATION = 5.0
MAX_GAP = 1.5
STALE = 10.0
FAULTS = {"ib_contention", "allreduce_pause"}


def identity(*values):
    # Length-prefixed fields prevent delimiter collisions in externally supplied IDs.
    return uuid5(NAMESPACE_URL, "lens-incident:" + "".join(f"{len(str(v))}:{v}" for v in values))


def event(connection, incident, kind, measured_at, reason, evidence_id=""):
    connection.execute(
        insert(IncidentEvent)
        .values(
            id=identity(incident["id"], kind, measured_at, evidence_id),
            incident_id=incident["id"],
            kind=kind,
            measured_at=measured_at,
            detail={"reason": reason, "evidence_sample_id": evidence_id or None},
        )
        .on_conflict_do_nothing()
    )


def context(connection, incident, at, snapshot):
    p = PredictionRecord.__table__
    windows = []
    for seconds in (300, 600):
        rows = (
            connection.execute(
                select(
                    p.c.status,
                    p.c.predicted_state,
                    func.count().label("n"),
                    func.min(p.c.measured_at).label("first"),
                    func.max(p.c.measured_at).label("last"),
                )
                .where(
                    p.c.run_pk == incident["run_pk"],
                    p.c.model_version == incident["model_version"],
                    p.c.node_id == incident["node_id"],
                    p.c.gpu_index == incident["gpu_index"],
                    p.c.collector_session_id == incident["collector_session_id"],
                    p.c.measured_at >= at - seconds,
                    p.c.measured_at <= at,
                    p.c.ingest_order <= snapshot,
                )
                .group_by(p.c.status, p.c.predicted_state)
            )
            .mappings()
            .all()
        )
        states, statuses = {}, {}
        for row in rows:
            statuses[row["status"]] = statuses.get(row["status"], 0) + row["n"]
            if row["predicted_state"]:
                states[row["predicted_state"]] = states.get(row["predicted_state"], 0) + row["n"]
        first = min((r["first"] for r in rows), default=at)
        last = max((r["last"] for r in rows), default=at)
        windows.append(
            dict(
                seconds=seconds,
                start=at - seconds,
                end=at,
                observations=sum(statuses.values()),
                observed_span_seconds=last - first,
                states=states,
                statuses=statuses,
            )
        )
    return {"snapshot": snapshot, "windows": windows}


class IncidentProcessor:
    def __init__(self, engine, *, chunk_size=500):
        if not 1 <= chunk_size <= 2000:
            raise ValueError("Incident chunk size must be between 1 and 2000")
        self.engine, self.chunk_size = engine, chunk_size

    def process_once(self):
        c, p = IncidentCursor.__table__, PredictionRecord.__table__
        with self.engine.begin() as connection:
            connection.execute(
                insert(c)
                .from_select(
                    ["run_pk", "model_version", "policy_version"],
                    select(
                        p.c.run_pk, p.c.model_version, func.cast(POLICY, c.c.policy_version.type)
                    ).distinct(),
                )
                .on_conflict_do_nothing()
            )
            pending = exists(
                select(p.c.sample_id).where(
                    p.c.run_pk == c.c.run_pk,
                    p.c.model_version == c.c.model_version,
                    p.c.ingest_order > c.c.last_ingest_order,
                )
            )
            cursor = (
                connection.execute(
                    select(c)
                    .where(c.c.policy_version == POLICY, pending)
                    .order_by(c.c.last_ingest_order, c.c.run_pk, c.c.model_version)
                    .limit(1)
                    .with_for_update(skip_locked=True)
                )
                .mappings()
                .one_or_none()
            )
            if cursor is None:
                return self._expire(connection)
            rows = (
                connection.execute(
                    select(p)
                    .where(
                        p.c.run_pk == cursor["run_pk"],
                        p.c.model_version == cursor["model_version"],
                        p.c.ingest_order > cursor["last_ingest_order"],
                    )
                    .order_by(p.c.ingest_order)
                    .limit(self.chunk_size)
                )
                .mappings()
                .all()
            )
            streams, incidents = {}, {}
            for row in rows:
                self._sample(connection, row, streams, incidents)
            for key, state in streams.items():
                connection.execute(
                    insert(IncidentStream)
                    .values(
                        id=key,
                        run_pk=cursor["run_pk"],
                        model_version=cursor["model_version"],
                        policy_version=POLICY,
                        state=state,
                    )
                    .on_conflict_do_update(index_elements=["id"], set_={"state": state})
                )
            for incident in incidents.values():
                connection.execute(
                    update(IncidentRecord)
                    .where(IncidentRecord.id == incident["id"])
                    .values(
                        **{
                            k: v
                            for k, v in incident.items()
                            if k not in ("id", "acknowledged_at", "acknowledged_by")
                        }
                    )
                )
            connection.execute(
                update(c)
                .where(
                    c.c.run_pk == cursor["run_pk"],
                    c.c.model_version == cursor["model_version"],
                    c.c.policy_version == POLICY,
                )
                .values(last_ingest_order=rows[-1]["ingest_order"])
            )
            return True

    def _sample(self, connection, row, streams, incidents):
        key = identity(
            row["run_pk"],
            row["model_version"],
            POLICY,
            row["node_id"],
            row["gpu_index"],
            row["collector_session_id"],
        )
        if key not in streams:
            saved = connection.scalar(select(IncidentStream.state).where(IncidentStream.id == key))
            streams[key] = dict(saved or {})
        stream = streams[key]
        at = row["measured_at"]
        # Late inputs cannot rewrite an already observed lifecycle or recover it.
        if row["status"] == "late_data" or at <= stream.get("last_at", -1):
            return
        phase = row["predicted_state"] if row["status"] == "predicted" else "unknown"
        same = phase == stream.get("phase") and at - stream.get("last_at", -1) <= MAX_GAP
        incident_id = stream.get("incident_id")
        incident = None
        if incident_id:
            incident_id = UUID(incident_id)
            if incident_id not in incidents:
                incidents[incident_id] = dict(
                    connection.execute(
                        select(IncidentRecord.__table__)
                        .where(IncidentRecord.id == incident_id)
                        .with_for_update()
                    )
                    .mappings()
                    .one()
                )
            incident = incidents[incident_id]
            if incident["status"] == "dismissed":
                incident = None
                stream["incident_id"] = None
                same = False
            broken = incident is not None and (
                at - stream["last_at"] > MAX_GAP
                or phase == "unknown"
                or (phase in FAULTS and phase != incident["fault"])
            )
            if broken:
                incident["status"] = "dismissed" if incident["confirmed_at"] is None else "stale"
                event(
                    connection,
                    incident,
                    incident["status"],
                    at,
                    "evidence_interrupted",
                    row["sample_id"],
                )
                incident = None
                stream["incident_id"] = None
        if not same:
            stream.update(segment_start=at, count=0)
        stream.update(last_at=at, phase=phase, count=stream.get("count", 0) + 1)
        if phase in FAULTS:
            if incident is None:
                incident_id = identity(key, row["sample_id"])
                incident = dict(
                    id=incident_id,
                    run_pk=row["run_pk"],
                    model_version=row["model_version"],
                    policy_version=POLICY,
                    node_id=row["node_id"],
                    gpu_index=row["gpu_index"],
                    collector_session_id=row["collector_session_id"],
                    fault=phase,
                    status="suspected",
                    first_at=at,
                    last_at=at,
                    last_abnormal_at=at,
                    confirmed_at=None,
                    recovered_at=None,
                    evidence={
                        "first_sample_id": row["sample_id"],
                        "last_sample_id": row["sample_id"],
                        "abnormal_observations": 0,
                        "step_sources": [],
                    },
                    acknowledged_at=None,
                    acknowledged_by=None,
                )
                connection.execute(insert(IncidentRecord).values(**incident))
                incidents[incident_id] = incident
                stream["incident_id"] = str(incident_id)
                event(
                    connection,
                    incident,
                    "suspected",
                    at,
                    "first_abnormal_prediction",
                    row["sample_id"],
                )
            incident.update(last_at=at, last_abnormal_at=at)
            evidence = incident["evidence"] = dict(incident["evidence"])
            evidence.update(
                abnormal_observations=evidence["abnormal_observations"] + 1,
                last_sample_id=row["sample_id"],
            )
            evidence["step_sources"] = sorted(
                set(evidence["step_sources"])
                | ({row["step_source"]} if row["step_source"] else set())
            )
            if (
                incident["confirmed_at"] is None
                and at - stream["segment_start"] >= DURATION
                and stream["count"] >= 3
            ):
                incident.update(status="confirmed", confirmed_at=at)
                evidence["confirmation_context"] = context(
                    connection, incident, at, row["ingest_order"]
                )
                event(
                    connection,
                    incident,
                    "confirmed",
                    at,
                    "sustained_abnormal_evidence",
                    row["sample_id"],
                )
            elif incident["status"] == "stale" and incident["confirmed_at"] is not None:
                incident["status"] = "confirmed"
                event(
                    connection,
                    incident,
                    "confirmed",
                    at,
                    "contiguous_evidence_resumed",
                    row["sample_id"],
                )
        elif phase == "healthy" and incident:
            incident["last_at"] = at
            if incident["confirmed_at"] is None:
                incident["status"] = "dismissed"
                event(
                    connection,
                    incident,
                    "dismissed",
                    at,
                    "insufficient_abnormal_duration",
                    row["sample_id"],
                )
                stream["incident_id"] = None
            elif at - stream["segment_start"] >= DURATION and stream["count"] >= 3:
                incident.update(status="recovered", recovered_at=at)
                incident["evidence"] = {
                    **incident["evidence"],
                    "healthy_since": stream["segment_start"],
                    "recovery_context": context(connection, incident, at, row["ingest_order"]),
                }
                event(
                    connection,
                    incident,
                    "recovered",
                    at,
                    "sustained_healthy_evidence",
                    row["sample_id"],
                )
                stream["incident_id"] = None

    def _expire(self, connection):
        c, p, i = IncidentCursor.__table__, PredictionRecord.__table__, IncidentRecord.__table__
        # Take the same cursor lock as processing. Never expire a partially drained
        # recording while its already committed recovery predictions are pending.
        pending = exists(
            select(p.c.sample_id).where(
                p.c.run_pk == c.c.run_pk,
                p.c.model_version == c.c.model_version,
                p.c.ingest_order > c.c.last_ingest_order,
            )
        )
        recently_processed = exists(
            select(p.c.sample_id).where(
                p.c.run_pk == i.c.run_pk,
                p.c.model_version == i.c.model_version,
                p.c.node_id == i.c.node_id,
                p.c.gpu_index == i.c.gpu_index,
                p.c.collector_session_id == i.c.collector_session_id,
                p.c.measured_at >= i.c.last_at,
                p.c.processed_at >= func.now() - timedelta(seconds=STALE),
            )
        )
        # A five-second batch alone spans <5s; allow the next freshly processed batch to confirm.
        can_expire = or_(i.c.confirmed_at.is_not(None), ~recently_processed)
        due = exists(
            select(i.c.id).where(
                i.c.run_pk == c.c.run_pk,
                i.c.model_version == c.c.model_version,
                i.c.policy_version == POLICY,
                i.c.status.in_(["suspected", "confirmed"]),
                i.c.last_at < time.time() - STALE,
                can_expire,
            )
        )
        cursor = (
            connection.execute(
                select(c)
                .where(c.c.policy_version == POLICY, ~pending, due)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            .mappings()
            .one_or_none()
        )
        if cursor is None:
            return False
        rows = (
            connection.execute(
                select(i)
                .where(
                    i.c.run_pk == cursor["run_pk"],
                    i.c.model_version == cursor["model_version"],
                    i.c.policy_version == POLICY,
                    i.c.status.in_(["suspected", "confirmed"]),
                    i.c.last_at < time.time() - STALE,
                    can_expire,
                )
                .limit(100)
                .with_for_update()
            )
            .mappings()
            .all()
        )
        for row in rows:
            status = "stale" if row["confirmed_at"] is not None else "dismissed"
            connection.execute(update(i).where(i.c.id == row["id"]).values(status=status))
            event(connection, row, status, row["last_at"], "no_new_evidence")
            # Suspicions expire permanently; a new fault after a gap starts a new ID.
            # Confirmed stale incidents retain their stream pointer so delayed,
            # measurement-contiguous recovery can still be observed.
        return bool(rows)
