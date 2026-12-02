"""Run-scoped leases fence asynchronous inference from ingestion and retries."""

from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from lens.storage.models import BatchRecord, InferenceModel, PredictionRecord, Run


class LostLease(RuntimeError):
    pass


@dataclass(frozen=True)
class Claim:
    batch_id: UUID
    run_pk: UUID
    token: UUID
    attempt: int


class WorkQueue:
    def __init__(self, engine, *, lease_seconds=60, max_attempts=3, settle_seconds=3):
        if (
            not 1 <= lease_seconds <= 300
            or not 1 <= max_attempts <= 10
            or not 0 <= settle_seconds <= 30
        ):
            raise ValueError("Invalid worker lease, retry or settle configuration")
        self.engine = engine
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.settle_seconds = settle_seconds

    def register(self, model):
        table = InferenceModel.__table__
        with self.engine.begin() as connection:
            connection.execute(
                insert(table)
                .values(
                    model_version=model.model_version,
                    feature_version=model.feature_version,
                    manifest_hash=model.manifest_hash,
                    manifest=model.manifest,
                )
                .on_conflict_do_nothing()
            )
            row = (
                connection.execute(
                    select(table).where(table.c.model_version == model.model_version)
                )
                .mappings()
                .one()
            )
            if (
                row["manifest_hash"] != model.manifest_hash
                or row["feature_version"] != model.feature_version
            ):
                raise ValueError("Registered model version already has different content")

    def claim(self):
        runs, batches = Run.__table__, BatchRecord.__table__
        first = (
            select(batches.c.id)
            .where(
                batches.c.run_pk == runs.c.id,
                batches.c.processing_status.in_(["pending", "processing"]),
                batches.c.compacted_at.is_(None),
            )
            .order_by(batches.c.received_at, batches.c.id)
            .limit(1)
            .correlate(runs)
            .scalar_subquery()
        )
        statement = (
            select(
                runs.c.id.label("run_pk"),
                batches.c.id.label("batch_id"),
                batches.c.processing_attempts,
            )
            .select_from(runs.join(batches, batches.c.id == first))
            .where(
                or_(
                    runs.c.inference_lease_until.is_(None),
                    runs.c.inference_lease_until <= func.now(),
                ),
                or_(batches.c.next_attempt_at.is_(None), batches.c.next_attempt_at <= func.now()),
                batches.c.received_at <= func.now() - timedelta(seconds=self.settle_seconds),
            )
            .order_by(batches.c.received_at, batches.c.id)
            .limit(1)
            .with_for_update(of=runs, skip_locked=True)
        )
        with self.engine.begin() as connection:
            row = connection.execute(statement).mappings().one_or_none()
            if row is None:
                return None
            token = uuid4()
            connection.execute(
                update(runs)
                .where(runs.c.id == row["run_pk"])
                .values(
                    inference_token=token,
                    inference_lease_until=func.now() + timedelta(seconds=self.lease_seconds),
                )
            )
            connection.execute(
                update(batches)
                .where(batches.c.id == row["batch_id"])
                .values(
                    processing_status="processing",
                    processing_attempts=min(self.max_attempts, row["processing_attempts"] + 1),
                    processing_error=None,
                    next_attempt_at=None,
                )
            )
            return Claim(row["batch_id"], row["run_pk"], token, row["processing_attempts"] + 1)

    def _own(self, connection, claim):
        runs = Run.__table__
        row = (
            connection.execute(
                select(runs)
                .where(
                    runs.c.id == claim.run_pk,
                    runs.c.inference_token == claim.token,
                    runs.c.inference_lease_until > func.now(),
                )
                .with_for_update()
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise LostLease("Run lease expired or was replaced")
        return row

    def heartbeat(self, claim):
        with self.engine.begin() as connection:
            self._own(connection, claim)
            connection.execute(
                update(Run)
                .where(Run.id == claim.run_pk)
                .values(inference_lease_until=func.now() + timedelta(seconds=self.lease_seconds))
            )

    def load(self, claim):
        with self.engine.begin() as connection:
            run = dict(self._own(connection, claim))
            batch = (
                connection.execute(
                    select(BatchRecord.__table__).where(BatchRecord.id == claim.batch_id)
                )
                .mappings()
                .one()
            )
            return run, dict(batch)

    def finish(self, claim, predictions, model):
        with self.engine.begin() as connection:
            self._own(connection, claim)
            if predictions:
                connection.execute(
                    insert(PredictionRecord).values(predictions).on_conflict_do_nothing()
                )
            connection.execute(
                update(BatchRecord)
                .where(BatchRecord.id == claim.batch_id)
                .values(
                    processing_status="completed",
                    processing_error=None,
                    processed_at=func.now(),
                    processing_model_version=model.model_version,
                )
            )
            connection.execute(
                update(Run)
                .where(Run.id == claim.run_pk)
                .values(inference_token=None, inference_lease_until=None)
            )

    def defer_for_steps(self, claim):
        with self.engine.begin() as connection:
            self._own(connection, claim)
            connection.execute(
                update(BatchRecord)
                .where(BatchRecord.id == claim.batch_id)
                .values(
                    processing_status="pending",
                    processing_attempts=claim.attempt - 1,
                    next_attempt_at=func.now() + timedelta(seconds=1),
                )
            )
            connection.execute(
                update(Run)
                .where(Run.id == claim.run_pk)
                .values(inference_token=None, inference_lease_until=None)
            )

    def fail(self, claim, code="inference_error"):
        with self.engine.begin() as connection:
            self._own(connection, claim)
            terminal = claim.attempt >= self.max_attempts
            connection.execute(
                update(BatchRecord)
                .where(BatchRecord.id == claim.batch_id)
                .values(
                    processing_status="failed" if terminal else "pending",
                    processing_error=code,
                    next_attempt_at=None
                    if terminal
                    else func.now() + timedelta(seconds=min(60, 2**claim.attempt)),
                    processed_at=func.now() if terminal else None,
                )
            )
            connection.execute(
                update(Run)
                .where(Run.id == claim.run_pk)
                .values(inference_token=None, inference_lease_until=None)
            )

    def mark_exhausted(self, claim):
        self.fail(claim, "attempts_exhausted")
