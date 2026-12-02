"""Read API responses and bounded chart statistics."""

from typing import Literal

from pydantic import Field

from lens.contracts.progress import TrainingSource
from lens.contracts.telemetry import Source, TelemetrySample, WireModel

DataStatus = Literal["fresh", "stale", "missing", "replay", "clock_skew"]


class SourceProgress(Source):
    sample_count: int
    last_measurement_at: float | None
    data_status: DataStatus


class RunInfo(WireModel):
    collection_state: Literal["unknown", "collecting", "stopped", "failed"] = "unknown"
    collection_ended_at: float | None = None
    compacted_before: float | None = None
    progress_count: int = 0
    training_sources: list[TrainingSource] = Field(default_factory=list)
    cluster_id: str
    run_id: str
    job_id: str
    mode: Literal["live", "replay"]
    created_at: float
    last_received_at: float
    first_measurement_at: float | None
    last_measurement_at: float | None
    sample_count: int
    batch_count: int
    data_status: DataStatus
    sources: list[SourceProgress]


class RunPage(WireModel):
    server_time: float
    items: list[RunInfo]
    next_cursor: str | None


class RunDetail(WireModel):
    server_time: float
    run: RunInfo


class TelemetryPage(WireModel):
    run_id: str
    start: float
    end: float
    snapshot: int
    items: list[TelemetrySample]
    next_cursor: str | None


class MetricStats(WireModel):
    mean: float | None
    min: float | None
    max: float | None
    count: int


class WindowStats(WireModel):
    sample_count: int
    flagged_sample_count: int
    legacy_step_alignment_count: int
    step_p95_ms: float | None
    metrics: dict[str, MetricStats]


class SeriesPoint(WireModel):
    timestamp: float
    node_id: str
    gpu_index: int
    sample_count: int
    metrics: dict[str, MetricStats]


class SeriesResponse(WireModel):
    run_id: str
    start: float
    end: float
    snapshot: int
    bucket_seconds: float
    max_points: int = Field(ge=1)
    points: list[SeriesPoint]
    stats: WindowStats
