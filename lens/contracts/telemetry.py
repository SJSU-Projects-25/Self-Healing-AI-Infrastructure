"""Strict wire types; validation never supplies synthetic healthy measurements."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

MAX_BODY_BYTES = 1_048_576
MAX_SAMPLES = 2_000
Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[\w.:-]+$")]
Timestamp = Annotated[float, Field(ge=0)]
NonNegative = Annotated[float, Field(ge=0)]
Sequence = Annotated[int, Field(ge=0, le=9_223_372_036_854_775_807)]
GpuIndex = Annotated[int, Field(ge=-1, le=2_147_483_647)]
MetricName = Literal[
    "gpu_util_pct",
    "gpu_mem_used_mb",
    "ib_port_xmit_data_delta",
    "ib_port_rcv_data_delta",
    "ib_port_xmit_packets_delta",
    "ib_port_rcv_packets_delta",
    "ib_port_xmit_wait_delta",
    "ib_port_xmit_discards_delta",
    "ib_sq_num_rnr_delta",
    "ib_sq_num_to_delta",
    "ddp_step_time_ms",
]
METRICS = (
    "gpu_util_pct",
    "gpu_mem_used_mb",
    "ib_port_xmit_data_delta",
    "ib_port_rcv_data_delta",
    "ib_port_xmit_packets_delta",
    "ib_port_rcv_packets_delta",
    "ib_port_xmit_wait_delta",
    "ib_port_xmit_discards_delta",
    "ib_sq_num_rnr_delta",
    "ib_sq_num_to_delta",
    "ddp_step_time_ms",
)
QualityReason = Literal[
    "warmup",
    "not_collected",
    "read_error",
    "counter_reset",
    "counter_saturated",
    "legacy_unknown",
    "legacy_alignment_unknown",
]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Source(WireModel):
    node_id: Identifier
    gpu_index: GpuIndex

    @property
    def key(self) -> tuple[str, int]:
        return self.node_id, self.gpu_index


class SourceStatus(Source):
    status: Literal["complete", "partial", "missing"]


class TelemetrySample(Source):
    sample_id: Identifier
    collector_session_id: Identifier
    sample_sequence: Sequence | None
    timestamp: Timestamp
    polling_interval_actual: Annotated[float, Field(gt=0)] | None
    gpu_util_pct: Annotated[float, Field(ge=0, le=100)] | None
    gpu_mem_used_mb: NonNegative | None
    ib_port_xmit_data_delta: NonNegative | None
    ib_port_rcv_data_delta: NonNegative | None
    ib_port_xmit_packets_delta: NonNegative | None
    ib_port_rcv_packets_delta: NonNegative | None
    ib_port_xmit_wait_delta: NonNegative | None
    ib_port_xmit_discards_delta: NonNegative | None
    ib_sq_num_rnr_delta: NonNegative | None
    ib_sq_num_to_delta: NonNegative | None
    ddp_step_time_ms: NonNegative | None
    step_time_observed_at: Timestamp | None
    quality: dict[MetricName, QualityReason]

    @model_validator(mode="after")
    def check_measurement_quality(self) -> Self:
        for metric in METRICS:
            if getattr(self, metric) is None and metric not in self.quality:
                raise ValueError(f"Missing metric {metric} requires a quality reason")
        step_time = self.ddp_step_time_ms
        observed_at = self.step_time_observed_at
        if observed_at is not None:
            if step_time is None:
                raise ValueError("A step observation timestamp requires a step duration")
            if observed_at > self.timestamp:
                raise ValueError("Step timing cannot use a future observation")
        elif step_time is not None:
            if self.quality.get("ddp_step_time_ms") != "legacy_alignment_unknown":
                raise ValueError("A measured step duration requires its observation timestamp")
        if self.gpu_index == -1 and (
            self.gpu_util_pct is not None or self.gpu_mem_used_mb is not None
        ):
            raise ValueError("An unknown GPU cannot carry measured GPU values")
        return self


class BatchIdentity(WireModel):
    cluster_id: Identifier
    run_id: Identifier
    producer_id: Identifier
    producer_session_id: Identifier
    batch_sequence: Annotated[int, Field(ge=1, le=9_223_372_036_854_775_807)]


class TelemetryBatch(BatchIdentity):
    schema_version: Literal["telemetry-v1"]
    mode: Literal["live", "replay"]
    job_id: Identifier
    window_start: Timestamp
    window_end: Timestamp
    created_at: Timestamp | None
    final: bool
    expected_sources: Annotated[list[Source], Field(min_length=1, max_length=256)]
    source_status: Annotated[list[SourceStatus], Field(min_length=1, max_length=256)]
    samples: Annotated[list[TelemetrySample], Field(min_length=1, max_length=MAX_SAMPLES)]

    @model_validator(mode="after")
    def check_batch_consistency(self) -> Self:
        if self.window_end <= self.window_start:
            raise ValueError("window_end must follow window_start")
        if self.mode == "live" and self.created_at is None:
            raise ValueError("Live batches require created_at")
        sources = {source.key for source in self.expected_sources}
        statuses = {source.key: source.status for source in self.source_status}
        if len(sources) != len(self.expected_sources):
            raise ValueError("Expected sources must be unique")
        if len(statuses) != len(self.source_status) or set(statuses) != sources:
            raise ValueError("Source status must cover each expected source exactly once")
        seen_ids: set[str] = set()
        seen_observations: set[tuple[str, str, int, float]] = set()
        seen_sequences: set[tuple[str, str, int, int]] = set()
        observed_sources = set()
        for sample in self.samples:
            if sample.sample_id in seen_ids:
                raise ValueError("Sample IDs must be unique within a batch")
            seen_ids.add(sample.sample_id)
            observation = (
                sample.collector_session_id,
                sample.node_id,
                sample.gpu_index,
                sample.timestamp,
            )
            if observation in seen_observations:
                raise ValueError("Repeated source observation in a batch")
            seen_observations.add(observation)
            if sample.sample_sequence is not None:
                sequence_key = (*observation[:3], sample.sample_sequence)
                if sequence_key in seen_sequences:
                    raise ValueError("Collector sequences must be unique per source")
                seen_sequences.add(sequence_key)
            if not self.window_start <= sample.timestamp < self.window_end:
                raise ValueError("Samples must fall inside [window_start, window_end)")
            if sample.key not in sources or statuses[sample.key] == "missing":
                raise ValueError("Sample source is unexpected or marked missing")
            observed_sources.add(sample.key)
            if self.mode == "live":
                if sample.sample_sequence is None:
                    raise ValueError("Live samples require a collector sequence")
                if any(reason.startswith("legacy_") for reason in sample.quality.values()):
                    raise ValueError("Legacy quality markers are only valid in replay mode")
        if any(
            status == "complete" and key not in observed_sources for key, status in statuses.items()
        ):
            raise ValueError("A complete source must contain a sample")
        return self

    @property
    def identity(self) -> BatchIdentity:
        return BatchIdentity.model_validate(
            self.model_dump(include=set(BatchIdentity.model_fields))
        )

    def canonical_bytes(self) -> bytes:
        """Hash semantic data independently of ordering and envelope creation time."""
        data = self.model_dump(mode="json", exclude={"created_at"})
        data["expected_sources"].sort(key=lambda row: (row["node_id"], row["gpu_index"]))
        data["source_status"].sort(key=lambda row: (row["node_id"], row["gpu_index"]))
        data["samples"].sort(key=lambda row: row["sample_id"])
        return json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")

    @property
    def payload_hash(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


DeviceText = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$")]


class GPUContext(WireModel):
    """Device facts observed beside a sample, not a cluster inventory assertion."""

    uuid: DeviceText | None
    model: DeviceText | None
    memory_total_mib: Annotated[float, Field(gt=0)] | None
    memory_quality: Literal["not_collected", "read_error"] | None

    @model_validator(mode="after")
    def require_capacity_quality(self) -> Self:
        if self.memory_total_mib is None and self.memory_quality is None:
            raise ValueError("Missing memory capacity requires a quality reason")
        return self


class TelemetrySampleV2(TelemetrySample):
    gpu_context: GPUContext | None

    @model_validator(mode="after")
    def check_device_context(self) -> Self:
        if self.gpu_index == -1 and self.gpu_context is not None:
            raise ValueError("Unknown GPU index cannot carry device context")
        context = self.gpu_context
        if (
            context is not None
            and context.memory_total_mib is not None
            and context.memory_quality is None
            and self.gpu_mem_used_mb is not None
            and "gpu_mem_used_mb" not in self.quality
            and self.gpu_mem_used_mb > context.memory_total_mib
        ):
            raise ValueError("Reliable used memory cannot exceed device capacity")
        return self


class TelemetryBatchV2(TelemetryBatch):
    schema_version: Literal["telemetry-v2"]
    samples: Annotated[list[TelemetrySampleV2], Field(min_length=1, max_length=MAX_SAMPLES)]


class RankSource(WireModel):
    rank: Annotated[int, Field(ge=0, le=255)]
    node_id: Identifier


class CompletedStep(RankSource):
    event_id: Identifier
    step_sequence: Annotated[int, Field(ge=1, le=9_223_372_036_854_775_807)]
    cuda_device_index: Annotated[int, Field(ge=0, le=255)]
    started_at: Timestamp
    completed_at: Timestamp
    duration_ms: Annotated[float, Field(gt=0, le=86_400_000)]
    items_processed: Annotated[int, Field(ge=1, le=2_147_483_647)]
    timing_method: Literal["cuda-synchronized-wall-v1", "cpu-wall-v1"]
    quality: Literal["valid", "warmup", "clock_adjusted"]

    @model_validator(mode="after")
    def check_clock(self) -> Self:
        if self.quality != "clock_adjusted" and (
            self.completed_at < self.started_at
            or abs((self.completed_at - self.started_at) * 1000 - self.duration_ms) > 100
        ):
            raise ValueError("Wall/monotonic timing disagreement requires clock_adjusted quality")
        return self


class TrainingProgressBatch(BatchIdentity):
    schema_version: Literal["training-progress-v1"]
    mode: Literal["live", "replay"]
    job_id: Identifier
    training_session_id: Identifier
    window_start: Timestamp
    window_end: Timestamp
    created_at: Timestamp | None
    final: bool
    expected_ranks: Annotated[list[RankSource], Field(min_length=1, max_length=256)]
    events: Annotated[list[CompletedStep], Field(min_length=1, max_length=1000)]

    @model_validator(mode="after")
    def check_progress(self) -> Self:
        if self.window_end <= self.window_start:
            raise ValueError("window_end must follow window_start")
        if self.mode == "live" and self.created_at is None:
            raise ValueError("Live batches require created_at")
        ranks = {source.rank: source.node_id for source in self.expected_ranks}
        if len(ranks) != len(self.expected_ranks) or set(ranks) != set(range(len(ranks))):
            raise ValueError("Declare each rank from zero to world size minus one exactly once")
        identities, sequences = set(), set()
        for event in self.events:
            if ranks.get(event.rank) != event.node_id:
                raise ValueError("Step rank/node differs from the declared placement")
            if not self.window_start <= event.completed_at < self.window_end:
                raise ValueError("Step completion must fall within the batch window")
            key = event.rank, event.step_sequence
            if event.event_id in identities or key in sequences:
                raise ValueError("Completed steps must have unique identities and rank sequences")
            identities.add(event.event_id)
            sequences.add(key)
        return self

    @property
    def identity(self) -> BatchIdentity:
        return BatchIdentity.model_validate(
            self.model_dump(include=set(BatchIdentity.model_fields))
        )

    @property
    def payload_hash(self) -> str:
        data = self.model_dump(mode="json", exclude={"created_at"})
        data["events"].sort(key=lambda row: row["event_id"])
        data["expected_ranks"].sort(key=lambda row: row["rank"])
        return hashlib.sha256(
            json.dumps(
                data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
        ).hexdigest()


Batch = Annotated[
    TelemetryBatch | TelemetryBatchV2 | TrainingProgressBatch, Field(discriminator="schema_version")
]
_batch_adapter = TypeAdapter(Batch)


class BatchReceipt(BatchIdentity):
    persisted: Literal[True]
    status: Literal["accepted", "duplicate"]
    payload_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    received_at: Timestamp

    @field_validator("persisted", mode="before")
    @classmethod
    def require_true(cls, value: object) -> object:
        if value is not True:
            raise ValueError("A durable receipt must explicitly set persisted=true")
        return value

    def matches(self, batch: TelemetryBatch) -> bool:
        identity = self.model_dump(include=set(BatchIdentity.model_fields))
        return identity == batch.identity.model_dump() and self.payload_hash == batch.payload_hash


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite JSON number: {value}")
    return result


def parse_json_object(body: bytes) -> dict[str, object]:
    """Parse bounded JSON before model validation, rejecting duplicate object keys."""
    if len(body) > MAX_BODY_BYTES:
        raise ValueError(f"Batch exceeds the {MAX_BODY_BYTES}-byte request limit")
    try:
        data = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as error:
        raise ValueError("JSON nesting exceeds the supported limit") from error
    if not isinstance(data, dict):
        raise ValueError("A batch must be a JSON object")
    return data


def parse_batch(body: bytes) -> TelemetryBatch | TelemetryBatchV2 | TrainingProgressBatch:
    return _batch_adapter.validate_python(parse_json_object(body))
