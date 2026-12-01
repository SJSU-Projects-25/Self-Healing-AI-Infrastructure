"""Observation-level diagnostics. These are not model predictions or incidents."""

from typing import Literal

from pydantic import Field

from lens.contracts.progress import TrainingProgress
from lens.contracts.telemetry import WireModel


class SourceSummary(WireModel):
    node_id: str
    gpu_index: int
    samples: int
    first_at: float
    last_at: float
    gpu_count: int
    gpu_mean: float | None
    gpu_p95: float | None
    gpu_max: float | None
    low_count: int
    busy_count: int
    memory_peak_mib: float | None
    gpu_models: list[str] = Field(default_factory=list)
    gpu_uuids: list[str] = Field(default_factory=list)
    capacity_count: int = 0
    capacity_min_mib: float | None = None
    capacity_max_mib: float | None = None
    memory_pct_count: int = 0
    memory_peak_pct: float | None = None
    packets_count: int
    packets_mean: float | None
    packets_peak: float | None
    wait_count: int
    wait_mean: float | None
    wait_peak: float | None
    step_count: int
    step_p95: float | None
    discards: float | None
    timeouts: float | None


class ObservationPoint(WireModel):
    timestamp: float
    node_id: str
    gpu_index: int
    samples: int
    gpu_count: int
    gpu: float | None
    gpu_min: float | None
    gpu_max: float | None
    memory: float | None
    packets: float | None
    wait: float | None
    step: float | None


class Finding(WireModel):
    id: str
    kind: Literal["observation", "measurement_gap"]
    title: str
    detail: str
    evidence: list[str]
    next_steps: list[str]
    start: float | None = None
    end: float | None = None


class PeerSpread(WireModel):
    max_pp: float | None
    paired_buckets: int
    divergent_buckets: int
    timestamp: float | None
    threshold_pp: float


class Investigation(WireModel):
    run_id: str
    start: float
    end: float
    snapshot: int
    bucket_seconds: float
    samples: int
    gpu_mean: float | None
    low_pct: float | None
    busy_pct: float | None
    gpu_count: int
    step_count: int
    network_count: int
    missing_sources: list[str]
    peer_spread: PeerSpread
    sources: list[SourceSummary]
    points: list[ObservationPoint]
    findings: list[Finding]
    method_version: str = "observation-v1"
    training: TrainingProgress | None = None
