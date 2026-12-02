import csv

import pytest

from lens.collection import BatchProducer, convert_row
from lens.contracts import parse_batch

FIELDS = ["timestamp", "node_id", "job_id", "gpu_index", "gpu_util_pct", "gpu_mem_used_mb"]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def producer(tmp_path, sources=None):
    return BatchProducer(
        tmp_path / "state.db",
        tmp_path / "out",
        cluster_id="sjsu",
        run_id="demo",
        job_id="42",
        sources=sources or [{"node_id": "g8", "gpu_index": 0}],
    )


def batches(tmp_path):
    return [
        parse_batch(path.read_bytes()) for path in sorted((tmp_path / "out").glob("batch_*.json"))
    ]


def test_restart_waits_for_complete_csv_records_and_preserves_ids(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024]])
    with source.open("ab") as handle:
        handle.write(b"101.5,g8,42,0,95")
    first = producer(tmp_path)
    assert first.read_file(source) == 1
    first.produce(now=110.0)
    sample_id = batches(tmp_path)[0].samples[0].sample_id
    first.close()
    with source.open("ab") as handle:
        handle.write(b",1024\n")
    second = producer(tmp_path)
    assert second.read_file(source) == 1
    assert second.read_file(source) == 0
    second.produce(now=115.0, final=True)
    saved = batches(tmp_path)
    assert sum(len(batch.samples) for batch in saved) == 2
    assert saved[0].samples[0].sample_id == sample_id
    assert saved[-1].final
    assert saved[-1].samples[0].sample_sequence == 1
    second.close()


def test_committed_outbox_recreates_unpublished_files_after_crash(tmp_path, monkeypatch):
    import lens.spool as module

    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024]])
    first = producer(tmp_path)
    first.read_file(source)
    with monkeypatch.context() as scoped:
        scoped.setattr(module, "write_batch", lambda *args: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            first.produce(now=110.0)
    first.close()
    second = producer(tmp_path)
    assert second.read_file(source) == 0
    second.reconcile()
    assert len(batches(tmp_path)) == 1
    second.close()


def test_truncation_and_rewritten_prefix_stop_without_reusing_cursor(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024]])
    batcher = producer(tmp_path)
    batcher.read_file(source)
    source.write_text("timestamp\n")
    with pytest.raises(ValueError, match="truncated"):
        batcher.read_file(source)
    write_csv(source, [[100.5, "g8", "42", 0, 98, 1024]])
    with pytest.raises(ValueError, match="prefix changed"):
        batcher.read_file(source)
    batcher.close()


def test_final_csv_partial_record_is_retained_as_error(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024]])
    with source.open("ab") as handle:
        handle.write(b"101,g8,42,0,90")
    batcher = producer(tmp_path)
    with pytest.raises(ValueError, match="incomplete record"):
        batcher.read_file(source, final=True)
    assert source.exists()
    assert batcher.connection.execute("SELECT count(*) FROM samples").fetchone()[0] == 0
    batcher.close()


def test_delayed_source_adds_samples_to_old_window_and_final_flush_keeps_tail(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024], [106.5, "g8", "42", 0, 91, 1024]])
    batcher = producer(
        tmp_path, [{"node_id": "g8", "gpu_index": 0}, {"node_id": "g9", "gpu_index": 0}]
    )
    batcher.read_file(source)
    batcher.produce(now=107.0)
    assert len(batches(tmp_path)) == 1
    assert batches(tmp_path)[0].source_status[1].status == "missing"
    late = tmp_path / "telemetry_g9.csv"
    write_csv(late, [[101.5, "g9", "42", 0, 50, 1024]])
    batcher.read_file(late)
    batcher.produce(now=107.0, final=True)
    saved = batches(tmp_path)
    assert sum(len(batch.samples) for batch in saved) == 3
    assert saved[1].window_start == saved[0].window_start
    assert saved[-1].final and saved[-1].samples[0].timestamp == 106.5
    batcher.close()


def test_unknown_or_future_step_alignment_is_not_used_as_live_measurement():
    row = dict(zip(FIELDS, ["100.5", "g8", "42", "0", "90", "1024"], strict=True))
    row.update(ddp_step_time_ms="20", step_time_observed_at="101")
    sample = convert_row(row, session="collector", sequence=1, job_id="42")
    assert sample["ddp_step_time_ms"] is None
    assert sample["quality"]["ddp_step_time_ms"] == "not_collected"


def test_state_cannot_be_reused_for_another_run(tmp_path):
    first = producer(tmp_path)
    first.close()
    with pytest.raises(ValueError, match="different run"):
        BatchProducer(
            tmp_path / "state.db",
            tmp_path / "out",
            cluster_id="sjsu",
            run_id="other-run",
            job_id="42",
            sources=[{"node_id": "g8", "gpu_index": 0}],
        )


def test_conflicting_completed_output_is_not_silently_reused(tmp_path):
    import json

    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024]])
    batcher = producer(tmp_path)
    batcher.read_file(source)
    batcher.produce(now=110.0)
    path = next((tmp_path / "out").glob("batch_*.json"))
    changed = json.loads(path.read_text())
    changed["samples"][0]["gpu_util_pct"] = 80.0
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="conflicting output"):
        batcher.reconcile()
    batcher.close()


def test_single_gpu_read_failure_drains_as_explicit_missing_measurement(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", 0, 90, 1024], [101.0, "g8", "42", -1, "", ""]])
    first = producer(tmp_path)
    assert first.read_file(source, final=True) == 2
    first.produce(now=110, final=True)
    saved = [s for b in batches(tmp_path) for s in b.samples]
    assert [s.gpu_index for s in saved] == [0, 0]
    assert saved[-1].gpu_util_pct is saved[-1].gpu_mem_used_mb is None
    assert saved[-1].quality["gpu_util_pct"] == "read_error"
    assert saved[-1].quality["gpu_mem_used_mb"] == "read_error"
    first.close()
    second = producer(tmp_path)
    assert second.read_file(source, final=True) == 0
    second.close()


def test_unknown_gpu_is_not_assigned_to_an_ambiguous_or_unexpected_source(tmp_path):
    source = tmp_path / "telemetry_g8.csv"
    write_csv(source, [[100.5, "g8", "42", -1, "", ""]])
    first = producer(
        tmp_path, sources=[{"node_id": "g8", "gpu_index": 0}, {"node_id": "g8", "gpu_index": 1}]
    )
    with pytest.raises(ValueError, match="unexpected node/GPU"):
        first.read_file(source, final=True)
    first.close()


def test_unknown_gpu_row_cannot_sneak_measurements_into_a_known_slot():
    row = dict(zip(FIELDS, ["100.5", "g8", "42", "-1", "90", "1024"], strict=True))
    with pytest.raises(ValueError, match="must not contain"):
        convert_row(row, session="collector", sequence=0, job_id="42", expected_gpu_index=0)


def test_read_failure_has_no_fabricated_v2_device_context():
    from lens.contracts.telemetry import TelemetrySampleV2

    row = dict(zip(FIELDS, ["100.5", "g8", "42", "-1", "", ""], strict=True))
    sample = convert_row(
        row,
        session="collector",
        sequence=0,
        job_id="42",
        expected_gpu_index=0,
        include_context=True,
    )
    validated = TelemetrySampleV2.model_validate(sample)
    assert validated.gpu_index == 0 and validated.gpu_context is None
    assert validated.gpu_util_pct is validated.gpu_mem_used_mb is None
