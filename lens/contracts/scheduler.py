"""Scheduler reports are distinct from measured GPU/model inputs."""

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from lens.contracts.telemetry import Identifier, NonNegative, Timestamp, WireModel

Count = Annotated[int, Field(ge=0, le=10_000_000)]


class SchedulerNode(WireModel):
    node_id: Identifier
    aliases: Annotated[list[Identifier], Field(min_length=1, max_length=8)]
    partitions: Annotated[list[Identifier], Field(max_length=64)]
    states: Annotated[list[Identifier], Field(min_length=1, max_length=32)]
    gpu_resources: Annotated[str, Field(max_length=512)] | None
    configured_gpus: Count | None
    allocated_gpus: Count | None
    configured_cpus: Count | None
    allocated_cpus: Count | None
    scheduler_memory_mb: NonNegative | None
    reserved_memory_mb: NonNegative | None
    reported_free_memory_mb: NonNegative | None
    reported_cpu_load: NonNegative | None
    boot_at: Timestamp | None
    reason: Annotated[str, Field(max_length=1024)] | None

    @model_validator(mode="after")
    def check_source(self) -> Self:
        if self.node_id not in self.aliases or len(set(self.aliases)) != len(self.aliases):
            raise ValueError("Node aliases must be unique and include node_id")
        if set(self.states) & {"DOWN", "NOT_RESPONDING", "UNKNOWN"} and (
            self.reported_free_memory_mb is not None or self.reported_cpu_load is not None
        ):
            raise ValueError("Offline-node measurements must be withheld")
        return self


class SchedulerSnapshot(WireModel):
    schema_version: Literal["scheduler-v1"] = "scheduler-v1"
    cluster_id: Identifier
    snapshot_id: Identifier
    observed_at: Timestamp
    controller_updated_at: Timestamp | None
    nodes: Annotated[list[SchedulerNode], Field(min_length=1, max_length=1024)]
    jobs: dict[Identifier, Count] | None
    pending_reasons: dict[Annotated[str, Field(max_length=128)], Count] | None
    dropped_snapshots: Count = 0

    @model_validator(mode="after")
    def unique_nodes(self) -> Self:
        aliases = {}
        for node in self.nodes:
            for alias in node.aliases:
                if alias in aliases:
                    raise ValueError("Node aliases must not overlap")
                aliases[alias] = node.node_id
        if self.jobs is not None and len(self.jobs) > 64:
            raise ValueError("Too many job states")
        if self.pending_reasons is not None and len(self.pending_reasons) > 64:
            raise ValueError("Too many pending reasons")
        return self

    @property
    def payload_hash(self):
        body = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()
