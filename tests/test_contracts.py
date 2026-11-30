import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from lens.contracts import BatchReceipt, TelemetryBatch, parse_batch
from lens.contracts.telemetry import MAX_BODY_BYTES, MAX_SAMPLES


def test_live_batch_round_trip_and_receipt(batch_payload):
    batch = parse_batch(json.dumps(batch_payload).encode())
    assert parse_batch(batch.model_dump_json().encode()) == batch
    receipt = BatchReceipt(
        **batch.identity.model_dump(),
        persisted=True,
        status="accepted",
        payload_hash=batch.payload_hash,
        received_at=108.0,
    )
    assert receipt.matches(batch)
    receipt.payload_hash = "0" * 64
    assert not receipt.matches(batch)


@pytest.mark.parametrize("persisted", [False, 1, "true", None])
def test_receipt_requires_literal_true(batch_payload, persisted):
    batch = TelemetryBatch.model_validate(batch_payload)
    with pytest.raises(ValidationError):
        BatchReceipt(
            **batch.identity.model_dump(),
            persisted=persisted,
            status="accepted",
            payload_hash=batch.payload_hash,
            received_at=108.0,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "telemetry-v2"),
        ("batch_sequence", True),
        ("batch_sequence", 2**63),
        ("window_start", "100"),
        ("final", "false"),
        ("window_end", 100.0),
        ("created_at", None),
    ],
)
def test_invalid_envelope_is_rejected(batch_payload, field, value):
    batch_payload[field] = value
    with pytest.raises(ValidationError):
        TelemetryBatch.model_validate(batch_payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gpu_util_pct", 101.0),
        ("gpu_mem_used_mb", -1.0),
        ("timestamp", 105.0),
        ("timestamp", 99.9),
        ("step_time_observed_at", 101.0),
        ("sample_sequence", None),
        ("polling_interval_actual", 0.0),
        ("gpu_index", True),
        ("gpu_util_pct", float("nan")),
    ],
)
def test_invalid_measurement_is_rejected(batch_payload, field, value):
    batch_payload["samples"][0][field] = value
    with pytest.raises(ValidationError):
        TelemetryBatch.model_validate(batch_payload)


def test_missing_measurement_needs_quality_reason(batch_payload):
    batch_payload["samples"][0]["ib_sq_num_rnr_delta"] = None
    with pytest.raises(ValidationError, match="quality reason"):
        TelemetryBatch.model_validate(batch_payload)
    batch_payload["samples"][0]["quality"]["ib_sq_num_rnr_delta"] = "read_error"
    batch = TelemetryBatch.model_validate(batch_payload)
    assert batch.samples[0].ib_sq_num_rnr_delta is None


def test_multiple_gpus_at_the_same_time_are_distinct(batch_payload):
    second = deepcopy(batch_payload["samples"][0])
    second.update(sample_id="sample-2", gpu_index=1)
    batch_payload["samples"].append(second)
    batch_payload["expected_sources"].append({"node_id": "g8", "gpu_index": 1})
    batch_payload["source_status"].append({"node_id": "g8", "gpu_index": 1, "status": "complete"})
    assert len(TelemetryBatch.model_validate(batch_payload).samples) == 2


def test_repeated_observation_or_sequence_is_rejected(batch_payload):
    second = deepcopy(batch_payload["samples"][0])
    second["sample_id"] = "sample-2"
    batch_payload["samples"].append(second)
    with pytest.raises(ValidationError, match="Repeated source"):
        TelemetryBatch.model_validate(batch_payload)
    second["timestamp"] = 101.0
    with pytest.raises(ValidationError, match="Collector sequences"):
        TelemetryBatch.model_validate(batch_payload)


@pytest.mark.parametrize("status", ["missing", "absent"])
def test_source_coverage_is_checked(batch_payload, status):
    if status == "missing":
        batch_payload["source_status"][0]["status"] = "missing"
    else:
        batch_payload["source_status"] = []
    with pytest.raises(ValidationError):
        TelemetryBatch.model_validate(batch_payload)


def test_hash_ignores_creation_time_and_list_order_but_detects_measurement_changes(batch_payload):
    second = deepcopy(batch_payload["samples"][0])
    second.update(sample_id="sample-2", sample_sequence=1, timestamp=101.0)
    batch_payload["samples"].append(second)
    first = TelemetryBatch.model_validate(batch_payload)
    batch_payload["samples"].reverse()
    batch_payload["created_at"] += 10
    reordered = TelemetryBatch.model_validate(batch_payload)
    assert first.payload_hash == reordered.payload_hash
    batch_payload["samples"][0]["gpu_util_pct"] = 20.0
    changed = TelemetryBatch.model_validate(batch_payload)
    assert changed.identity == first.identity
    assert changed.payload_hash != first.payload_hash


@pytest.mark.parametrize(
    "body",
    [
        b'{"x":1,"x":2}',
        b'{"x":{"a":1,"a":2}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":1e999}',
        b"[]",
    ],
)
def test_invalid_json_is_rejected_before_schema_validation(body):
    with pytest.raises(ValueError):
        parse_batch(body)


def test_limits_and_unknown_fields(batch_payload):
    with pytest.raises(ValueError, match="request limit"):
        parse_batch(b" " * (MAX_BODY_BYTES + 1))
    batch_payload["unexpected"] = "ignored?"
    with pytest.raises(ValidationError, match="Extra inputs"):
        TelemetryBatch.model_validate(batch_payload)
    del batch_payload["unexpected"]
    batch_payload["samples"] *= MAX_SAMPLES + 1
    with pytest.raises(ValidationError, match="at most"):
        TelemetryBatch.model_validate(batch_payload)
