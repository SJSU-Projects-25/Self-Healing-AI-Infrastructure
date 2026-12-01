"""Persist a receipt and pending work together before acknowledging delivery."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Engine, func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from lens.contracts import BatchReceipt, TelemetryBatch, TrainingProgressBatch
from lens.storage.database import SCHEMA_REVISION
from lens.storage.errors import IngestionConflict
from lens.storage.models import BatchRecord, PublisherCredential, Run
from lens.storage.progress import project_progress
from lens.storage.projection import project_samples


@dataclass(frozen=True)
class Publisher:
    id: UUID
    cluster_id: str
    permission: str = "publish"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class BatchStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    def ready(self) -> bool:
        with self.engine.connect() as connection:
            versions = (
                connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
            )
        return versions == [SCHEMA_REVISION]

    def authenticate(self, token: str, permission: str = "publish") -> Publisher | None:
        table = PublisherCredential.__table__
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(table.c.id, table.c.cluster_id, table.c.permission).where(
                        table.c.token_hash == token_hash(token),
                        table.c.revoked_at.is_(None),
                        table.c.permission == permission,
                    )
                )
                .mappings()
                .one_or_none()
            )
        return Publisher(**row) if row else None

    def create_publisher(
        self, name: str, cluster_id: str, token: str, permission: str = "publish"
    ) -> UUID:
        if permission not in ("read", "publish", "operate"):
            raise ValueError("Credential permission must be read, publish or operate")
        with self.engine.begin() as connection:
            return connection.execute(
                insert(PublisherCredential)
                .values(
                    name=name,
                    cluster_id=cluster_id,
                    token_hash=token_hash(token),
                    permission=permission,
                )
                .returning(PublisherCredential.id)
            ).scalar_one()

    def revoke_publisher(self, credential_id: UUID) -> bool:
        with self.engine.begin() as connection:
            return (
                connection.execute(
                    update(PublisherCredential)
                    .where(PublisherCredential.id == credential_id)
                    .values(revoked_at=func.now())
                ).rowcount
                == 1
            )

    def accept(self, batch: TelemetryBatch, publisher: Publisher) -> BatchReceipt:
        if batch.cluster_id != publisher.cluster_id or publisher.permission != "publish":
            raise PermissionError("Publisher is not authorized for this cluster")
        runs, batches = Run.__table__, BatchRecord.__table__
        digest = batch.payload_hash
        with self.engine.begin() as connection:
            connection.execute(
                insert(runs)
                .values(
                    cluster_id=batch.cluster_id,
                    run_id=batch.run_id,
                    job_id=batch.job_id,
                    mode=batch.mode,
                    expected_sources=[],
                )
                .on_conflict_do_nothing(constraint="uq_runs_cluster_run")
            )
            # Serialize each run so concurrent retries and metadata changes are consistent.
            run = (
                connection.execute(
                    select(runs)
                    .where(runs.c.cluster_id == batch.cluster_id, runs.c.run_id == batch.run_id)
                    .with_for_update()
                )
                .mappings()
                .one()
            )
            if run["job_id"] != batch.job_id or run["mode"] != batch.mode:
                raise IngestionConflict("Run identity already belongs to another job or mode")
            identity = {
                "run_pk": run["id"],
                "producer_id": batch.producer_id,
                "producer_session_id": batch.producer_session_id,
                "batch_sequence": batch.batch_sequence,
            }
            record = (
                connection.execute(
                    insert(batches)
                    .values(
                        **identity,
                        publisher_id=publisher.id,
                        payload_hash=digest,
                        payload=batch.model_dump(mode="json"),
                        processing_status="pending",
                    )
                    .on_conflict_do_nothing(constraint="uq_batches_identity")
                    .returning(batches.c.id, batches.c.payload_hash, batches.c.received_at)
                )
                .mappings()
                .one_or_none()
            )
            accepted = record is not None
            if not accepted:
                record = (
                    connection.execute(
                        select(batches.c.payload_hash, batches.c.received_at).where(
                            *(getattr(batches.c, key) == value for key, value in identity.items())
                        )
                    )
                    .mappings()
                    .one()
                )
                if record["payload_hash"] != digest:
                    raise IngestionConflict("Batch identity already exists with different content")
            else:
                is_progress = isinstance(batch, TrainingProgressBatch)
                projected = (project_progress if is_progress else project_samples)(
                    connection, batch, run, record["id"]
                )
                sources = {
                    (source["node_id"], source["gpu_index"]) for source in run["expected_sources"]
                }
                if not is_progress:
                    sources.update(source.key for source in batch.expected_sources)
                if len(sources) > 256:
                    raise IngestionConflict("A run may contain at most 256 sources")
                connection.execute(
                    update(runs)
                    .where(runs.c.id == run["id"])
                    .values(
                        **projected,
                        expected_sources=[
                            {"node_id": node, "gpu_index": gpu} for node, gpu in sorted(sources)
                        ],
                        last_received_at=func.greatest(runs.c.last_received_at, func.now()),
                    )
                )
            receipt = BatchReceipt(
                **batch.identity.model_dump(),
                persisted=True,
                status="accepted" if accepted else "duplicate",
                payload_hash=digest,
                received_at=record["received_at"].timestamp(),
            )
        # Exiting engine.begin commits before a receipt is returned to the HTTP layer.
        return receipt
