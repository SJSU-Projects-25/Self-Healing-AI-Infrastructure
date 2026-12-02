import json
import sys
import time

import pytest

from lens.publisher import Publisher
from lens.recording import SegmentedRecording
from scripts import run_demo_gateway
from tests.test_collection import write_csv
from tests.test_publisher import receipt


@pytest.mark.parametrize("segmented", [False, True])
def test_rolling_gateway_drains_completed_input_larger_than_one_read(
    tmp_path, monkeypatch, segmented
):
    root = tmp_path / "deployment"
    run = root / "results" / "42"
    run.mkdir(parents=True)
    (root / "publisher_token").write_text("x" * 43)
    (run / "source_0").write_text("g8")
    (run / "COMPLETE_g8").touch()
    (run / "exit_code_g8").write_text("0")
    source = run / "telemetry_g8.csv"
    start = time.time() - 500
    write_csv(source, [[start + i * 0.5, "g8", "42", 0, 90, 1024] for i in range(300)])
    if segmented:
        header, *lines = source.read_text().splitlines(keepends=True)
        source.unlink()
        writer = SegmentedRecording(source, header=header, segment_bytes=1024, max_segments=64)
        for line in lines:
            writer.write(line)
        writer.close()
    delivered = []

    def send(endpoint, token, batch):
        delivered.extend(sample.sample_id for sample in batch.samples)
        return receipt(batch)

    monkeypatch.setattr(
        run_demo_gateway,
        "Publisher",
        lambda endpoint, token, state: Publisher(endpoint, token, state, send=send),
    )
    monkeypatch.setattr(run_demo_gateway.time, "sleep", lambda seconds: None)
    state = tmp_path / "state"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gateway",
            "--root",
            str(root),
            "--job-id",
            "42",
            "--nodes",
            "1",
            "--state-dir",
            str(state),
            "--rolling-spool",
            "--endpoint",
            "https://example.test/api/v1/batches",
        ],
    )
    assert run_demo_gateway.main() == 0
    assert len(delivered) == len(set(delivered)) == 300
    status = json.loads((state / "spool-status.json").read_text())
    assert (
        sum(s["statistics"]["acknowledged"]["records"] for s in status["streams"].values()) == 300
    )
    assert not list((state / "outgoing/telemetry").glob("batch_*.json"))
    assert source.exists() is not segmented
    if segmented:
        assert not list(source.with_name(source.name + ".segments").glob("*.csv"))


@pytest.mark.parametrize("scheduler_timeout", [False, True])
def test_allocation_gateway_drains_before_finalizing(tmp_path, monkeypatch, scheduler_timeout):
    root = tmp_path / "deployment"
    run = root / "results/42"
    run.mkdir(parents=True)
    (root / "publisher_token").write_text("x" * 43)
    (run / "source_0").write_text("g8")
    if not scheduler_timeout:
        (run / "COMPLETE_g8").touch()
        (run / "exit_code_g8").write_text("0")
    else:
        import subprocess

        def slow_scheduler(*args, **kwargs):
            (run / "COMPLETE_g8").touch()
            (run / "exit_code_g8").write_text("0")
            raise subprocess.TimeoutExpired("squeue", 10)

        monkeypatch.setattr(run_demo_gateway.subprocess, "run", slow_scheduler)
    write_csv(run / "telemetry_g8.csv", [[time.time() - 2, "g8", "42", 0, 90, 1024]])
    delivered = []
    finalized = []

    def send(endpoint, token, batch):
        delivered.append(batch.run_id)
        return receipt(batch)

    def finalize(endpoint, token_file, run_id, state):
        assert delivered == ["gpu-job-42"]
        finalized.append((run_id, state))

    monkeypatch.setattr(
        run_demo_gateway,
        "Publisher",
        lambda endpoint, token, state: Publisher(endpoint, token, state, send=send),
    )
    monkeypatch.setattr(run_demo_gateway, "finalize_collection", finalize)
    monkeypatch.setattr(run_demo_gateway.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gateway",
            "--root",
            str(root),
            "--job-id",
            "42",
            "--nodes",
            "1",
            "--run-id",
            "gpu-job-42",
            "--allocation-lifetime",
            "--max-seconds",
            "0",
            "--state-dir",
            str(tmp_path / "state"),
            "--rolling-spool",
            "--endpoint",
            "https://example.test/api/v1/batches",
        ],
    )
    assert run_demo_gateway.main() == 0
    assert finalized == [("gpu-job-42", "stopped")]
