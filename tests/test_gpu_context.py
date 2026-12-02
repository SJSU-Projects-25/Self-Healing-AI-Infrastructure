import csv
import importlib.util
import json
import signal
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from lens.collection import BatchProducer, convert_row
from lens.contracts import TelemetryBatchV2, parse_batch


def v2_payload(payload):
    result = deepcopy(payload)
    result["schema_version"] = "telemetry-v2"
    for sample in result["samples"]:
        sample["gpu_context"] = {
            "uuid": "GPU-fixture-0",
            "model": "Tesla P100-PCIE-12GB",
            "memory_total_mib": 12288.0,
            "memory_quality": None,
        }
    return result


def test_v1_hash_stays_frozen_and_v2_context_is_hashed(batch_payload):
    assert parse_batch(json.dumps(batch_payload).encode()).payload_hash == (
        "28c2cc7f333613818a001b2818fc57317c99892b6dd5ab842e654792621c84f4"
    )
    payload = v2_payload(batch_payload)
    first = parse_batch(json.dumps(payload).encode())
    assert isinstance(first, TelemetryBatchV2)
    assert parse_batch(first.model_dump_json().encode()) == first
    payload["samples"][0]["gpu_context"]["memory_total_mib"] = 16384.0
    assert parse_batch(json.dumps(payload).encode()).payload_hash != first.payload_hash


@pytest.mark.parametrize("capacity", [0.0, -1.0, True, "12288", float("inf"), 100.0])
def test_invalid_or_contradictory_capacity_is_rejected(batch_payload, capacity):
    payload = v2_payload(batch_payload)
    payload["samples"][0]["gpu_context"]["memory_total_mib"] = capacity
    with pytest.raises(ValidationError):
        TelemetryBatchV2.model_validate(payload)


def test_unknown_capacity_and_device_identity_remain_explicit(batch_payload):
    payload = v2_payload(batch_payload)
    context = payload["samples"][0]["gpu_context"]
    context["memory_total_mib"] = None
    with pytest.raises(ValidationError, match="quality reason"):
        TelemetryBatchV2.model_validate(payload)
    context["memory_quality"] = "not_collected"
    assert TelemetryBatchV2.model_validate(payload).samples[0].gpu_context.memory_total_mib is None
    context["uuid"] = "GPU-\ninvalid"
    with pytest.raises(ValidationError):
        TelemetryBatchV2.model_validate(payload)
    payload["samples"][0].update(gpu_index=-1, gpu_util_pct=None, gpu_mem_used_mb=None)
    payload["samples"][0]["quality"].update(
        gpu_util_pct="not_collected", gpu_mem_used_mb="not_collected"
    )
    context["uuid"] = None
    with pytest.raises(ValidationError, match="Unknown GPU"):
        TelemetryBatchV2.model_validate(payload)


def test_csv_v2_preserves_existing_capacity_and_prevents_state_version_switch(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["timestamp", "node_id", "job_id", "gpu_index", "gpu_mem_used_mb", "gpu_mem_total_mb"]
        )
        writer.writerow([100.5, "g8", "42", 0, 1024, 12288])
    settings = dict(
        cluster_id="sjsu",
        run_id="capacity",
        job_id="42",
        sources=[{"node_id": "g8", "gpu_index": 0}],
    )
    producer = BatchProducer(
        tmp_path / "state.db", tmp_path / "out", schema_version="telemetry-v2", **settings
    )
    try:
        producer.read_file(source)
        producer.produce(now=110.0, final=True)
    finally:
        producer.close()
    batch = parse_batch(next((tmp_path / "out").glob("batch_*.json")).read_bytes())
    context = batch.samples[0].gpu_context
    assert context.memory_total_mib == 12288.0
    assert context.uuid is None and context.model is None
    with pytest.raises(ValueError, match="different run/source settings"):
        BatchProducer(tmp_path / "state.db", tmp_path / "out", **settings)


@pytest.mark.parametrize(
    "raw,reason", [("", "not_collected"), ("N/A", "read_error"), ("512", "read_error")]
)
def test_csv_capacity_errors_do_not_discard_the_gpu_measurement(raw, reason):
    row = {
        "timestamp": "100.5",
        "node_id": "g8",
        "job_id": "42",
        "gpu_index": "0",
        "gpu_util_pct": "90",
        "gpu_mem_used_mb": "1024",
        "gpu_mem_total_mb": raw,
    }
    sample = convert_row(row, session="collector", sequence=0, job_id="42", include_context=True)
    assert sample["gpu_util_pct"] == 90.0
    assert sample["gpu_context"]["memory_total_mib"] is None
    assert sample["gpu_context"]["memory_quality"] == reason


def test_poller_reads_device_identity_in_the_existing_gpu_query(monkeypatch):
    # Load the standalone poller without installing process-wide signal handlers.
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    spec = importlib.util.spec_from_file_location(
        "lens_test_poller", Path(__file__).parents[1] / "src/telemetry_poller.py"
    )
    poller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(poller)
    queries = []

    def query(command, **kwargs):
        queries.append(command)
        return '0, 90, 1024, 12288, GPU-fixture-0, "GPU model, edition"\n'

    monkeypatch.setattr(subprocess, "check_output", query)
    gpu = poller.poll_gpu()[0]
    assert gpu["gpu_uuid"] == "GPU-fixture-0"
    assert gpu["gpu_model"] == "GPU model, edition"
    assert gpu["gpu_mem_total_mb"] == 12288.0
    assert "uuid,name" in queries[0][1]
    assert {"gpu_uuid", "gpu_model"} <= set(poller.build_fieldnames())
