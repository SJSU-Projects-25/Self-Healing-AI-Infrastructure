from typing import Literal

from lens.contracts.telemetry import WireModel


class ServingModel(WireModel):
    model_version: str
    feature_version: str
    manifest_hash: str
    stage: Literal["experimental"]
    allreduce_pause_threshold: float
    alerts_enabled: Literal[False] = False


class Prediction(WireModel):
    sample_id: str
    node_id: str
    gpu_index: int
    measured_at: float
    status: Literal["predicted", "warming_up", "unavailable", "unsupported", "late_data"]
    reason: str | None
    predicted_state: Literal["healthy", "allreduce_pause", "ib_contention"] | None
    probabilities: dict[str, float] | None
    step_source: str | None
    step_observed_at: float | None
    context_start: float | None
    processed_at: float


class PredictionSummary(WireModel):
    sample_count: int
    processed_count: int
    statuses: dict[str, int]
    states: dict[str, int]


class QueueStatus(WireModel):
    pending: int
    processing: int
    completed: int
    failed: int
    oldest_pending_seconds: float | None


class PredictionPage(WireModel):
    server_time: float
    run_id: str
    start: float
    end: float
    snapshot: int
    model: ServingModel | None
    summary: PredictionSummary
    queue: QueueStatus
    items: list[Prediction]
    next_cursor: str | None
