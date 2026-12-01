from typing import Literal
from uuid import UUID

from lens.contracts.telemetry import WireModel


class Incident(WireModel):
    id: UUID
    model_version: str
    policy_version: str
    node_id: str
    gpu_index: int
    collector_session_id: str
    fault: Literal["ib_contention", "allreduce_pause"]
    status: Literal["suspected", "confirmed", "recovered", "stale", "dismissed"]
    first_at: float
    last_at: float
    last_abnormal_at: float
    confirmed_at: float | None
    recovered_at: float | None
    evidence: dict
    acknowledged_at: float | None
    acknowledged_by: UUID | None


class Incidents(WireModel):
    run_id: str
    mode: Literal["live", "replay"]
    server_time: float
    start: float
    end: float
    items: list[Incident]
    counts: dict[str, int]
    total: int
    truncated: bool
    pending_predictions: int
    policy_version: str
    external_notifications_enabled: Literal[False] = False


class Transition(WireModel):
    id: UUID
    kind: str
    measured_at: float
    recorded_at: float
    detail: dict


class IncidentDetail(WireModel):
    incident: Incident
    events: list[Transition]
    event_count: int
    events_truncated: bool
