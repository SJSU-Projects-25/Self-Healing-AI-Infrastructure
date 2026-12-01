"""Read models for unique completed steps, independent of poller sample counts."""

from lens.contracts.telemetry import RankSource, WireModel


class TrainingSource(RankSource):
    training_session_id: str


class RankProgress(TrainingSource):
    event_count: int
    valid_count: int
    warmup_count: int
    clock_adjusted_count: int
    mean_ms: float | None
    p95_ms: float | None
    max_ms: float | None
    measured_ms: float | None
    items_processed: int | None
    items_per_measured_second: float | None
    first_completed_at: float
    last_completed_at: float
    timing_methods: list[str]


class ProgressPoint(TrainingSource):
    timestamp: float
    valid_count: int
    mean_ms: float | None
    max_ms: float | None


class TrainingProgress(WireModel):
    snapshot: int
    event_count: int
    valid_count: int
    warmup_count: int
    clock_adjusted_count: int
    p95_ms: float | None
    bucket_seconds: float
    ranks: list[RankProgress]
    points: list[ProgressPoint]
    missing_ranks: list[TrainingSource]
