import json
from copy import deepcopy

import pytest

from lens.contracts import parse_batch
from lens.contracts.legacy import adapt_legacy_batch
from lens.contracts.telemetry import METRICS
from lens.replay import main, write_batch


@pytest.fixture
def legacy_payload(batch_payload):
    sample = batch_payload["samples"][0]
    return {
        "schema_version": "health-v1",
        "run_id": "legacy-run",
        "batch_sequence": 1,
        "batch_start_timestamp": sample["timestamp"],
        "batch_end_timestamp": sample["timestamp"],
        "samples": [
            {
                name: sample[name]
                for name in (*METRICS, "timestamp", "node_id", "polling_interval_actual")
            }
        ],
        "predictions": [{"predicted_state": "healthy"}],
    }


def adapt(payload, **kwargs):
    return adapt_legacy_batch(
        json.dumps(payload).encode(), cluster_id="sjsu", job_id="example-job", **kwargs
    )


def test_legacy_import_requires_explicit_gpu_assumption(legacy_payload):
    with pytest.raises(ValueError, match="omits gpu_index"):
        adapt(legacy_payload)
    batch = adapt(legacy_payload, legacy_gpu_index=0)
    assert batch.mode == "replay"
    assert batch.created_at is None
    assert batch.samples[0].sample_sequence is None
    assert batch.samples[0].quality["ddp_step_time_ms"] == "legacy_alignment_unknown"
    assert batch.samples[0].step_time_observed_at is None
    assert batch.samples[0].ddp_step_time_ms == 20.0
    assert batch.source_status[0].status == "partial"
    assert "predictions" not in batch.model_dump()


def test_legacy_ids_are_stable_and_do_not_conflate_gpus(legacy_payload):
    original = adapt(legacy_payload, legacy_gpu_index=0)
    legacy_payload["predictions"] = [{"predicted_state": "ib_contention"}]
    repeated = adapt(legacy_payload, legacy_gpu_index=0)
    assert repeated.payload_hash == original.payload_hash
    second_gpu = adapt(legacy_payload, legacy_gpu_index=1)
    assert second_gpu.samples[0].sample_id != original.samples[0].sample_id


def test_legacy_missing_fields_remain_null(legacy_payload):
    del legacy_payload["samples"][0]["ib_sq_num_to_delta"]
    batch = adapt(legacy_payload, legacy_gpu_index=0)
    assert batch.samples[0].ib_sq_num_to_delta is None
    assert batch.samples[0].quality["ib_sq_num_to_delta"] == "legacy_unknown"


def test_invalid_legacy_measurement_is_reported(legacy_payload):
    legacy_payload["samples"][0]["node_id"] = {"invalid": "node"}
    with pytest.raises(ValueError):
        adapt(legacy_payload, legacy_gpu_index=0)


def test_atomic_output_is_repeatable_and_refuses_conflicts(tmp_path, legacy_payload):
    batch = adapt(legacy_payload, legacy_gpu_index=0)
    path = write_batch(batch, tmp_path)
    original = path.read_bytes()
    assert parse_batch(original).payload_hash == batch.payload_hash
    assert write_batch(batch, tmp_path) == path
    assert not list(tmp_path.glob("*.tmp"))
    changed = deepcopy(legacy_payload)
    changed["samples"][0]["gpu_util_pct"] = 10.0
    with pytest.raises(ValueError, match="conflicting"):
        write_batch(adapt(changed, legacy_gpu_index=0), tmp_path)
    assert path.read_bytes() == original


def test_replay_cli_reports_counts_and_preserves_source(tmp_path, legacy_payload, capsys):
    source = tmp_path / "old.json"
    source.write_text(json.dumps(legacy_payload))
    original = source.read_bytes()
    args = [
        "--input",
        str(source),
        "--output-dir",
        str(tmp_path / "converted"),
        "--cluster-id",
        "sjsu",
        "--job-id",
        "example-job",
        "--legacy-gpu-index",
        "0",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {"mode": "replay", "batches": 1, "samples": 1}
    assert main(args) == 0
    assert source.read_bytes() == original


def test_cli_failure_does_not_create_output(tmp_path, legacy_payload, capsys):
    source = tmp_path / "old.json"
    source.write_text(json.dumps(legacy_payload))
    output = tmp_path / "converted"
    assert (
        main(
            [
                "--input",
                str(source),
                "--output-dir",
                str(output),
                "--cluster-id",
                "sjsu",
                "--job-id",
                "example-job",
            ]
        )
        == 1
    )
    assert "omits gpu_index" in capsys.readouterr().err
    assert not output.exists()
