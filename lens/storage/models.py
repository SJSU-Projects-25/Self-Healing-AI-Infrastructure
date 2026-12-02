from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    String,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "pk": "pk_%(table_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
        }
    )


class PublisherCredential(Base):
    __tablename__ = "publisher_credentials"
    __table_args__ = (
        CheckConstraint("permission IN ('publish', 'read', 'operate')", name="permission"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(128))
    cluster_id: Mapped[str] = mapped_column(String(128))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    permission: Mapped[str] = mapped_column(String(8), server_default="publish")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (
        UniqueConstraint("cluster_id", "run_id", name="uq_runs_cluster_run"),
        CheckConstraint("mode IN ('live', 'replay')", name="mode"),
        Index("ix_runs_cluster_created", "cluster_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    cluster_id: Mapped[str] = mapped_column(String(128))
    run_id: Mapped[str] = mapped_column(String(128))
    job_id: Mapped[str] = mapped_column(String(128))
    mode: Mapped[str] = mapped_column(String(8))
    expected_sources: Mapped[list[dict]] = mapped_column(JSONB)
    source_progress: Mapped[list[dict]] = mapped_column(JSONB, server_default="[]")
    sample_count: Mapped[int] = mapped_column(BigInteger, server_default="0")
    batch_count: Mapped[int] = mapped_column(BigInteger, server_default="0")
    last_ingest_order: Mapped[int] = mapped_column(BigInteger, server_default="0")
    last_progress_order: Mapped[int] = mapped_column(BigInteger, server_default="0")
    progress_count: Mapped[int] = mapped_column(BigInteger, server_default="0")
    training_sources: Mapped[list[dict]] = mapped_column(JSONB, server_default="[]")
    inference_token: Mapped[UUID | None] = mapped_column(Uuid)
    inference_lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_measurement_at: Mapped[float | None] = mapped_column(Float)
    last_measurement_at: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    collection_state: Mapped[str] = mapped_column(String(16), server_default="unknown")
    collection_ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    compacted_before: Mapped[float | None] = mapped_column(Float)


class BatchRecord(Base):
    __tablename__ = "batches"
    __table_args__ = (
        UniqueConstraint(
            "run_pk",
            "producer_id",
            "producer_session_id",
            "batch_sequence",
            name="uq_batches_identity",
        ),
        CheckConstraint("batch_sequence >= 1", name="positive_sequence"),
        CheckConstraint("payload_hash ~ '^[0-9a-f]{64}$'", name="payload_hash"),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="processing_status",
        ),
        Index("ix_batches_pending_received", "processing_status", "received_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    run_pk: Mapped[UUID] = mapped_column(ForeignKey("runs.id", ondelete="RESTRICT"))
    publisher_id: Mapped[UUID] = mapped_column(
        ForeignKey("publisher_credentials.id", ondelete="RESTRICT")
    )
    producer_id: Mapped[str] = mapped_column(String(128))
    producer_session_id: Mapped[str] = mapped_column(String(128))
    batch_sequence: Mapped[int] = mapped_column(BigInteger)
    payload_hash: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict] = mapped_column(JSONB)
    processing_status: Mapped[str] = mapped_column(String(16), server_default="pending")
    processing_attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    processing_error: Mapped[str | None] = mapped_column(String(64))
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    processing_model_version: Mapped[str | None] = mapped_column(String(128))
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    compacted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SampleRecord(Base):
    __tablename__ = "telemetry_samples"
    __table_args__ = (
        UniqueConstraint(
            "run_pk",
            "collector_session_id",
            "node_id",
            "gpu_index",
            "measured_at",
            name="uq_samples_observation",
        ),
        UniqueConstraint(
            "run_pk",
            "collector_session_id",
            "node_id",
            "gpu_index",
            "sample_sequence",
            name="uq_samples_sequence",
        ),
        Index("ix_samples_run_time", "run_pk", "measured_at", "sample_id"),
        Index(
            "ix_samples_run_source_time",
            "run_pk",
            "node_id",
            "gpu_index",
            "measured_at",
            "sample_id",
        ),
    )

    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    sample_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    first_batch_id: Mapped[UUID] = mapped_column(ForeignKey("batches.id", ondelete="RESTRICT"))
    ingest_order: Mapped[int] = mapped_column(BigInteger, Identity())
    collector_session_id: Mapped[str] = mapped_column(String(128))
    sample_sequence: Mapped[int | None] = mapped_column(BigInteger)
    measured_at: Mapped[float] = mapped_column(Float)
    node_id: Mapped[str] = mapped_column(String(128))
    gpu_index: Mapped[int] = mapped_column(Integer)
    polling_interval_actual: Mapped[float | None] = mapped_column(Float)
    gpu_util_pct: Mapped[float | None] = mapped_column(Float)
    gpu_mem_used_mb: Mapped[float | None] = mapped_column(Float)
    gpu_context: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    ib_port_xmit_data_delta: Mapped[float | None] = mapped_column(Float)
    ib_port_rcv_data_delta: Mapped[float | None] = mapped_column(Float)
    ib_port_xmit_packets_delta: Mapped[float | None] = mapped_column(Float)
    ib_port_rcv_packets_delta: Mapped[float | None] = mapped_column(Float)
    ib_port_xmit_wait_delta: Mapped[float | None] = mapped_column(Float)
    ib_port_xmit_discards_delta: Mapped[float | None] = mapped_column(Float)
    ib_sq_num_rnr_delta: Mapped[float | None] = mapped_column(Float)
    ib_sq_num_to_delta: Mapped[float | None] = mapped_column(Float)
    ddp_step_time_ms: Mapped[float | None] = mapped_column(Float)
    step_time_observed_at: Mapped[float | None] = mapped_column(Float)
    quality: Mapped[dict] = mapped_column(JSONB)


class TrainingStepRecord(Base):
    __tablename__ = "training_steps"
    __table_args__ = (
        UniqueConstraint(
            "run_pk",
            "training_session_id",
            "rank",
            "step_sequence",
            name="uq_training_steps_sequence",
        ),
        Index("ix_training_steps_run_time", "run_pk", "completed_at", "event_id"),
        Index("ix_training_steps_run_node_time", "run_pk", "node_id", "completed_at"),
    )

    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    first_batch_id: Mapped[UUID] = mapped_column(ForeignKey("batches.id", ondelete="RESTRICT"))
    ingest_order: Mapped[int] = mapped_column(BigInteger, Identity())
    training_session_id: Mapped[str] = mapped_column(String(128))
    rank: Mapped[int] = mapped_column(Integer)
    node_id: Mapped[str] = mapped_column(String(128))
    step_sequence: Mapped[int] = mapped_column(BigInteger)
    cuda_device_index: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[float] = mapped_column(Float)
    completed_at: Mapped[float] = mapped_column(Float)
    duration_ms: Mapped[float] = mapped_column(Float)
    items_processed: Mapped[int] = mapped_column(Integer)
    timing_method: Mapped[str] = mapped_column(String(40))
    quality: Mapped[str] = mapped_column(String(24))


class InferenceModel(Base):
    __tablename__ = "inference_models"

    model_version: Mapped[str] = mapped_column(String(128), primary_key=True)
    feature_version: Mapped[str] = mapped_column(String(128))
    manifest_hash: Mapped[str] = mapped_column(String(64))
    manifest: Mapped[dict] = mapped_column(JSONB)
    registered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class PredictionRecord(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_incident_cursor", "run_pk", "model_version", "ingest_order"),
        Index("ix_predictions_run_time", "run_pk", "measured_at", "sample_id"),
        Index(
            "ix_predictions_stream_time",
            "run_pk",
            "node_id",
            "gpu_index",
            "collector_session_id",
            "measured_at",
        ),
    )

    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    sample_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    model_version: Mapped[str] = mapped_column(
        ForeignKey("inference_models.model_version", ondelete="RESTRICT"), primary_key=True
    )
    first_batch_id: Mapped[UUID] = mapped_column(ForeignKey("batches.id", ondelete="RESTRICT"))
    feature_version: Mapped[str] = mapped_column(String(128))
    ingest_order: Mapped[int] = mapped_column(BigInteger, Identity())
    collector_session_id: Mapped[str] = mapped_column(String(128))
    node_id: Mapped[str] = mapped_column(String(128))
    gpu_index: Mapped[int] = mapped_column(Integer)
    measured_at: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(32))
    reason: Mapped[str | None] = mapped_column(String(64))
    predicted_state: Mapped[str | None] = mapped_column(String(32))
    probabilities: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    step_source: Mapped[str | None] = mapped_column(String(32))
    step_observed_at: Mapped[float | None] = mapped_column(Float)
    context_start: Mapped[float | None] = mapped_column(Float)
    processed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class IncidentCursor(Base):
    __tablename__ = "incident_cursors"
    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    model_version: Mapped[str] = mapped_column(
        ForeignKey("inference_models.model_version", ondelete="RESTRICT"), primary_key=True
    )
    policy_version: Mapped[str] = mapped_column(String(64), primary_key=True)
    last_ingest_order: Mapped[int] = mapped_column(BigInteger, server_default="0")


class IncidentStream(Base):
    __tablename__ = "incident_streams"
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    run_pk: Mapped[UUID] = mapped_column(ForeignKey("runs.id", ondelete="RESTRICT"), index=True)
    model_version: Mapped[str] = mapped_column(
        ForeignKey("inference_models.model_version", ondelete="RESTRICT")
    )
    policy_version: Mapped[str] = mapped_column(String(64))
    state: Mapped[dict] = mapped_column(JSONB)


class IncidentRecord(Base):
    __tablename__ = "incidents"
    __table_args__ = (
        CheckConstraint(
            "status IN ('suspected','confirmed','recovered','stale','dismissed')", name="status"
        ),
        Index("ix_incidents_run_time", "run_pk", "first_at", "id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    run_pk: Mapped[UUID] = mapped_column(ForeignKey("runs.id", ondelete="RESTRICT"))
    model_version: Mapped[str] = mapped_column(
        ForeignKey("inference_models.model_version", ondelete="RESTRICT")
    )
    policy_version: Mapped[str] = mapped_column(String(64))
    node_id: Mapped[str] = mapped_column(String(128))
    gpu_index: Mapped[int] = mapped_column(Integer)
    collector_session_id: Mapped[str] = mapped_column(String(128))
    fault: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    first_at: Mapped[float] = mapped_column(Float)
    last_at: Mapped[float] = mapped_column(Float)
    last_abnormal_at: Mapped[float] = mapped_column(Float)
    confirmed_at: Mapped[float | None] = mapped_column(Float)
    recovered_at: Mapped[float | None] = mapped_column(Float)
    evidence: Mapped[dict] = mapped_column(JSONB)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    acknowledged_by: Mapped[UUID | None] = mapped_column(
        ForeignKey("publisher_credentials.id", ondelete="RESTRICT")
    )


class IncidentEvent(Base):
    __tablename__ = "incident_events"
    __table_args__ = (Index("ix_incident_events_incident_order", "incident_id", "sequence"),)
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    incident_id: Mapped[UUID] = mapped_column(ForeignKey("incidents.id", ondelete="RESTRICT"))
    sequence: Mapped[int] = mapped_column(BigInteger, Identity())
    kind: Mapped[str] = mapped_column(String(32))
    measured_at: Mapped[float] = mapped_column(Float)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    detail: Mapped[dict] = mapped_column(JSONB)


class EmailDelivery(Base):
    __tablename__ = "email_deliveries"
    __table_args__ = (CheckConstraint("status IN ('pending','sent','expired')", name="status"),)
    event_id: Mapped[UUID] = mapped_column(ForeignKey("incident_events.id"), primary_key=True)
    recipient: Mapped[str] = mapped_column(String(254), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), server_default="pending")
    attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error: Mapped[str | None] = mapped_column(String(64))


class MetricRollup(Base):
    __tablename__ = "metric_rollups"
    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    gpu_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    bucket_start: Mapped[float] = mapped_column(Float, primary_key=True)
    observations: Mapped[int] = mapped_column(BigInteger)
    first_at: Mapped[float] = mapped_column(Float)
    last_at: Mapped[float] = mapped_column(Float)
    metrics: Mapped[dict] = mapped_column(JSONB)
    predictions: Mapped[dict] = mapped_column(JSONB)


class TrainingRollup(Base):
    __tablename__ = "training_rollups"
    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    node_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    training_session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)
    bucket_start: Mapped[float] = mapped_column(Float, primary_key=True)
    observations: Mapped[int] = mapped_column(BigInteger)
    valid_count: Mapped[int] = mapped_column(BigInteger)
    warmup_count: Mapped[int] = mapped_column(BigInteger)
    clock_adjusted_count: Mapped[int] = mapped_column(BigInteger)
    sum_ms: Mapped[float | None] = mapped_column(Float)
    min_ms: Mapped[float | None] = mapped_column(Float)
    max_ms: Mapped[float | None] = mapped_column(Float)
    items_processed: Mapped[int | None] = mapped_column(BigInteger)
    first_at: Mapped[float] = mapped_column(Float)
    last_at: Mapped[float] = mapped_column(Float)


class EvidenceWindow(Base):
    __tablename__ = "evidence_windows"
    run_pk: Mapped[UUID] = mapped_column(
        ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
    )
    bucket_start: Mapped[float] = mapped_column(Float, primary_key=True)
    reasons: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SchedulerBucket(Base):
    __tablename__ = "scheduler_buckets"
    cluster_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    bucket_start: Mapped[float] = mapped_column(Float, primary_key=True)
    observed_at: Mapped[float] = mapped_column(Float)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    payload_hash: Mapped[str] = mapped_column(String(64))
    snapshot: Mapped[dict] = mapped_column(JSONB)
    statistics: Mapped[dict] = mapped_column(JSONB)
