"""Atomic five-minute scheduler summaries with the latest report in each bucket."""

import math
import time

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from lens.storage.errors import IngestionConflict
from lens.storage.models import SchedulerBucket


def totals(snapshot):
    nodes = snapshot.nodes

    def complete_sum(name):
        values = [getattr(n, name) for n in nodes]
        return sum(values) if all(v is not None for v in values) else None

    return dict(
        nodes=len(nodes),
        configured_gpus=complete_sum("configured_gpus"),
        allocated_gpus=complete_sum("allocated_gpus"),
        allocated_cpus=complete_sum("allocated_cpus"),
        down_nodes=sum(bool(set(n.states) & {"DOWN", "NOT_RESPONDING", "UNKNOWN"}) for n in nodes),
        drained_nodes=sum("DRAIN" in n.states for n in nodes),
        running_jobs=snapshot.jobs.get("RUNNING", 0) if snapshot.jobs is not None else None,
        pending_jobs=snapshot.jobs.get("PENDING", 0) if snapshot.jobs is not None else None,
    )


def accept(engine, publisher, snapshot, *, now=None):
    now = time.time() if now is None else now
    if publisher.permission != "publish" or snapshot.cluster_id != publisher.cluster_id:
        raise PermissionError("Publisher is not authorized for this cluster")
    if snapshot.observed_at > now + 5 or snapshot.observed_at < now - 3720:
        raise ValueError("Scheduler observation must be within the last hour and not future-dated")
    bucket = math.floor(snapshot.observed_at / 300) * 300
    identity = dict(cluster_id=snapshot.cluster_id, bucket_start=bucket)
    digest = snapshot.payload_hash
    values = totals(snapshot)
    statistics = {
        k: dict(count=1 if v is not None else 0, sum=v or 0, min=v, max=v)
        for k, v in values.items()
    }
    table = SchedulerBucket.__table__
    with engine.begin() as connection:
        created = connection.execute(
            insert(table)
            .values(
                **identity,
                observed_at=snapshot.observed_at,
                payload_hash=digest,
                snapshot=snapshot.model_dump(mode="json"),
                statistics=statistics,
            )
            .on_conflict_do_nothing()
            .returning(table.c.cluster_id)
        ).scalar_one_or_none()
        status = "accepted"
        if created is None:
            row = (
                connection.execute(
                    select(table)
                    .where(
                        table.c.cluster_id == snapshot.cluster_id, table.c.bucket_start == bucket
                    )
                    .with_for_update()
                )
                .mappings()
                .one()
            )
            if snapshot.observed_at == row["observed_at"]:
                if row["payload_hash"] != digest:
                    raise IngestionConflict("Observation timestamp already has different content")
                status = "duplicate"
            elif snapshot.observed_at < row["observed_at"]:
                status = "superseded"
            else:
                merged = row["statistics"]
                for name, value in values.items():
                    if value is None:
                        continue
                    stats = merged[name]
                    stats["count"] += 1
                    stats["sum"] += value
                    stats["min"] = value if stats["min"] is None else min(value, stats["min"])
                    stats["max"] = value if stats["max"] is None else max(value, stats["max"])
                connection.execute(
                    update(table)
                    .where(
                        table.c.cluster_id == snapshot.cluster_id, table.c.bucket_start == bucket
                    )
                    .values(
                        observed_at=snapshot.observed_at,
                        received_at=func.now(),
                        payload_hash=digest,
                        snapshot=snapshot.model_dump(mode="json"),
                        statistics=merged,
                    )
                )
    return dict(
        cluster_id=snapshot.cluster_id,
        snapshot_id=snapshot.snapshot_id,
        payload_hash=digest,
        status=status,
    )


def overview(engine, cluster_id):
    now = time.time()
    t = SchedulerBucket.__table__
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
        latest = (
            connection.execute(
                select(t)
                .where(t.c.cluster_id == cluster_id)
                .order_by(t.c.bucket_start.desc())
                .limit(1)
            )
            .mappings()
            .first()
        )
        rows = (
            connection.execute(
                select(t.c.bucket_start, t.c.statistics)
                .where(
                    t.c.cluster_id == cluster_id,
                    t.c.bucket_start >= math.floor((now - 86400) / 300) * 300,
                    t.c.bucket_start <= now,
                )
                .order_by(t.c.bucket_start)
            )
            .mappings()
            .all()
        )
    if latest is None:
        return dict(
            cluster_id=cluster_id,
            server_time=now,
            status="missing",
            snapshot=None,
            received_at=None,
            history=[],
        )
    observed = latest["observed_at"]
    received = latest["received_at"].timestamp()
    status = (
        "clock_skew"
        if observed > now + 5
        else "fresh"
        if now - observed <= 180 and now - received <= 180
        else "stale"
    )
    return dict(
        cluster_id=cluster_id,
        server_time=now,
        status=status,
        snapshot=latest["snapshot"],
        received_at=received,
        history=[
            dict(
                timestamp=r["bucket_start"],
                metrics={
                    k: dict(**v, mean=v["sum"] / v["count"] if v["count"] else None)
                    for k, v in r["statistics"].items()
                },
            )
            for r in rows
        ],
    )
