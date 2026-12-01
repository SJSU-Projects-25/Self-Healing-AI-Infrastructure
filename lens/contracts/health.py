"""Window-scoped model evidence; these are not persisted operational incidents."""

from typing import Literal

from lens.contracts.telemetry import Source, WireModel


class HealthBucket(WireModel):
    node_id: str
    gpu_index: int
    index: int
    states: dict[str, int]


class Detection(WireModel):
    id: str
    node_id: str
    gpu_index: int
    state: Literal["ib_contention", "allreduce_pause"]
    first_at: float
    last_at: float
    observations: int
    recovery: Literal["observed", "not_observed", "ongoing"]
    recovered_at: float | None
    step_sources: list[str]


class HealthView(WireModel):
    run_id: str
    mode: Literal["live", "replay"]
    start: float
    end: float
    server_time: float
    snapshot: int
    model_version: str | None
    policy_version: Literal["sustained-v1"] = "sustained-v1"
    minimum_duration_seconds: float = 5.0
    maximum_gap_seconds: float = 1.5
    bucket_seconds: float
    bucket_count: int
    sources: list[Source]
    buckets: list[HealthBucket]
    detections: list[Detection]
    detection_count: int
    detections_truncated: bool
    notifications_enabled: Literal[False] = False
