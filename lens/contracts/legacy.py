"""Import health-v1 batches without pretending they are live collector output."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Literal

from pydantic import Field

from .telemetry import (
    METRICS,
    Identifier,
    TelemetryBatch,
    TelemetrySample,
    Timestamp,
    WireModel,
    parse_json_object,
)


class LegacyBatch(WireModel):
    schema_version: Literal["health-v1"]
    run_id: Identifier
    batch_sequence: Annotated[int, Field(ge=1)]
    batch_start_timestamp: Timestamp
    batch_end_timestamp: Timestamp
    samples: Annotated[list[dict[str, object]], Field(min_length=1, max_length=2_000)]
    predictions: list[dict[str, object]] | None = None


def _stable_id(*parts: object) -> str:
    value = json.dumps(parts, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def adapt_legacy_batch(
    body: bytes,
    *,
    cluster_id: str,
    job_id: str,
    legacy_gpu_index: int | None = None,
) -> TelemetryBatch:
    """Keep old IDs and measurements stable across repeated directory imports.

    health-v1 omitted GPU identity and completed-step observation time. GPU
    identity needs an explicit operator assumption; unknown timing stays flagged.
    """
    if legacy_gpu_index is not None and (type(legacy_gpu_index) is not int or legacy_gpu_index < 0):
        raise ValueError("legacy_gpu_index must be a nonnegative integer")
    legacy = LegacyBatch.model_validate(parse_json_object(body))
    if legacy.batch_end_timestamp < legacy.batch_start_timestamp:
        raise ValueError("Legacy batch end precedes its start")
    session = "legacy-" + _stable_id(cluster_id, legacy.run_id)
    samples = []
    for raw in legacy.samples:
        extra = set(raw) - (
            set(METRICS) | {"timestamp", "node_id", "gpu_index", "polling_interval_actual"}
        )
        if extra:
            raise ValueError(f"Unknown legacy sample fields: {sorted(extra)}")
        gpu_index = raw.get("gpu_index", legacy_gpu_index)
        if gpu_index is None:
            raise ValueError("Legacy payload omits gpu_index; supply the known single-GPU index")
        metrics = {name: raw.get(name) for name in METRICS}
        quality = {name: "legacy_unknown" for name, value in metrics.items() if value is None}
        if metrics["ddp_step_time_ms"] is not None:
            quality["ddp_step_time_ms"] = "legacy_alignment_unknown"
        timestamp = raw.get("timestamp")
        identity_timestamp = float(timestamp) if type(timestamp) in (int, float) else timestamp
        samples.append(
            TelemetrySample.model_validate(
                {
                    **metrics,
                    "node_id": raw.get("node_id"),
                    "gpu_index": gpu_index,
                    "sample_id": _stable_id(
                        cluster_id, legacy.run_id, raw.get("node_id"), gpu_index, identity_timestamp
                    ),
                    "collector_session_id": session,
                    "sample_sequence": None,
                    "timestamp": raw.get("timestamp"),
                    "polling_interval_actual": raw.get("polling_interval_actual"),
                    "step_time_observed_at": None,
                    "quality": quality,
                }
            )
        )
    # Legacy end metadata is inclusive, unlike the new half-open windows.
    window_end = math.nextafter(legacy.batch_end_timestamp, math.inf)
    sources = sorted({sample.key for sample in samples})
    return TelemetryBatch.model_validate(
        {
            "schema_version": "telemetry-v1",
            "mode": "replay",
            "cluster_id": cluster_id,
            "job_id": job_id,
            "run_id": legacy.run_id,
            "producer_id": "legacy-import",
            "producer_session_id": session,
            "batch_sequence": legacy.batch_sequence,
            "window_start": legacy.batch_start_timestamp,
            "window_end": window_end,
            "created_at": None,
            "final": False,
            "expected_sources": [{"node_id": node, "gpu_index": gpu} for node, gpu in sources],
            # Completeness and missing nodes cannot be reconstructed from one old batch.
            "source_status": [
                {"node_id": node, "gpu_index": gpu, "status": "partial"} for node, gpu in sources
            ],
            "samples": samples,
        }
    )
