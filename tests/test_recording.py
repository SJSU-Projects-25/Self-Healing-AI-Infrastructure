import csv
import io
import json
from types import SimpleNamespace

import pytest

from lens import recording
from lens.contracts import parse_batch
from lens.progress_collection import ProgressProducer
from lens.recording import SegmentedRecording, recording_paths, retire_segments
from tests.test_collection import FIELDS, producer


def csv_recording(path, **kwargs):
    buffer = io.StringIO(newline="")
    fields = FIELDS + ["collector_session_id", "sample_sequence"]
    csv.writer(buffer).writerow(fields)
    target = SegmentedRecording(path, header=buffer.getvalue(), **kwargs)
    return target, csv.writer(target)


def test_rotation_preserves_collector_identity_and_sequence_across_restart(tmp_path):
    target, writer = csv_recording(tmp_path / "telemetry_g8.csv", segment_bytes=180)
    for sequence in range(6):
        writer.writerow([100 + sequence / 2, "g8", "42", 0, 90, 1024, "stable-session", sequence])
    target.close()
    paths = recording_paths(tmp_path, "telemetry_*.csv", rolling=True)
    assert len(paths) > 1
    first = producer(tmp_path)
    assert first.read_file(paths[0]) > 0
    first.close()
    second = producer(tmp_path)
    for path in paths:
        second.read_file(path)
    second.produce(now=110, final=True)
    samples = [
        sample
        for p in second.output.glob("*.json")
        for sample in parse_batch(p.read_bytes()).samples
    ]
    assert sorted(s.sample_sequence for s in samples) == list(range(6))
    assert {s.collector_session_id for s in samples} == {"stable-session"}
    retire_segments(second, tmp_path)
    assert not recording_paths(tmp_path, "telemetry_*.csv", rolling=True)
    assert second.connection.execute("SELECT count(*) FROM files").fetchone()[0] == 0
    assert second.connection.execute("SELECT count(*) FROM samples").fetchone()[0] == 6
    second.close()


def test_quota_never_removes_unread_segments_and_error_survives_close(tmp_path):
    target = SegmentedRecording(tmp_path / "steps_session.jsonl", segment_bytes=10, max_segments=2)
    target.write("123456\n")
    target.write("abcdef\n")
    with pytest.raises(OSError, match="Unread recording quota"):
        target.write("987654\n")
    target.close()
    assert [p.read_text() for p in sorted(target.root.glob("*.jsonl"))] == ["123456\n", "abcdef\n"]
    status = json.loads((target.root / "status.json").read_text())
    assert status["error"] == "raw_quota" and status["closed"]
    assert status["records"] == 2


def test_low_space_refuses_record_before_consuming_it(tmp_path, monkeypatch):
    target = SegmentedRecording(tmp_path / "telemetry.csv")
    monkeypatch.setattr(recording.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="free-space reserve"):
        target.write("sample\n")
    target.close()
    assert not list(target.root.glob("*.csv"))
    assert json.loads((target.root / "status.json").read_text())["error"] == "free_space"


def test_retire_waits_for_seal_and_complete_cursor_and_recovers_after_unlink(tmp_path, monkeypatch):
    target, writer = csv_recording(tmp_path / "telemetry_g8.csv")
    writer.writerow([100, "g8", "42", 0, 90, 1024, "stable", 0])
    writer.writerow([101, "g8", "42", 0, 90, 1024, "stable", 1])
    first = producer(tmp_path)
    path = next(target.root.glob("*.csv"))
    first.read_file(path, max_rows=1)
    retire_segments(first, tmp_path)
    assert path.exists()
    target.close()
    retire_segments(first, tmp_path)
    assert path.exists()
    first.read_file(path)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            recording, "sync_directory", lambda path: (_ for _ in ()).throw(OSError("crash"))
        )
        with pytest.raises(OSError, match="crash"):
            retire_segments(first, tmp_path)
    assert not path.exists()
    retire_segments(first, tmp_path)
    assert not list(target.root.glob("*.sealed"))
    assert first.connection.execute("SELECT count(*) FROM files").fetchone()[0] == 0
    assert first.connection.execute("SELECT count(*) FROM samples").fetchone()[0] == 2
    first.close()


def test_time_rotation_and_final_unsealed_segment_cleanup(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(recording.time, "monotonic", lambda: clock[0])
    target, writer = csv_recording(tmp_path / "telemetry_g8.csv")
    writer.writerow([100, "g8", "42", 0, 90, 1024, "stable", 0])
    clock[0] = 61
    writer.writerow([101, "g8", "42", 0, 90, 1024, "stable", 1])
    paths = sorted(target.root.glob("*.csv"))
    assert len(paths) == 2
    first = producer(tmp_path)
    for path in paths:
        first.read_file(path)
    retire_segments(first, tmp_path)
    assert not paths[0].exists() and paths[1].exists()
    # Simulate a terminated writer that could not seal its last flushed segment.
    target.handle.close()
    target.handle = None
    retire_segments(first, tmp_path, final=True)
    assert not paths[1].exists()
    first.close()


def test_managed_symlink_is_rejected_and_archival_files_are_preserved(tmp_path):
    historic = tmp_path / "telemetry_historic.csv"
    historic.write_text("historical research\n")
    assert recording_paths(tmp_path, "telemetry_*.csv", rolling=False) == [historic]
    root = tmp_path / "telemetry_g8.csv.segments"
    root.mkdir()
    (root / "000001.csv").symlink_to(historic)
    with pytest.raises(ValueError, match="symbolic links"):
        recording_paths(tmp_path, "telemetry_*.csv", rolling=True)
    with pytest.raises(ValueError, match="require the rolling gateway"):
        recording_paths(tmp_path, "telemetry_*.csv", rolling=False)
    assert historic.read_text() == "historical research\n"


def test_progress_segments_preserve_event_ids_and_retire_durable_records(
    tmp_path, progress_payload
):
    config = {
        key: progress_payload[key]
        for key in (
            "cluster_id",
            "run_id",
            "job_id",
            "training_session_id",
            "expected_ranks",
            "mode",
        )
    }
    target = SegmentedRecording(tmp_path / "steps_session_rank0.jsonl", segment_bytes=900)
    for sequence in range(1, 4):
        event = {
            **progress_payload["events"][0],
            "job_id": config["job_id"],
            "training_session_id": config["training_session_id"],
            "world_size": 2,
            "step_sequence": sequence,
            "event_id": f"event-{sequence}",
        }
        target.write(json.dumps(event) + "\n")
    target.close()
    paths = sorted(target.root.glob("*.jsonl"))
    assert len(paths) > 1
    first = ProgressProducer(tmp_path / "state.db", tmp_path / "out", **config)
    for path in paths:
        first.read_file(path, final=True)
    first.produce(now=110, final=True)
    retire_segments(first, tmp_path)
    events = [
        event for p in first.output.glob("*.json") for event in parse_batch(p.read_bytes()).events
    ]
    assert {e.event_id for e in events} == {"event-1", "event-2", "event-3"}
    assert not list(target.root.glob("*.jsonl"))
    assert first.connection.execute("SELECT count(*) FROM cursors").fetchone()[0] == 0
    first.close()


def test_live_segment_syncs_once_per_second_before_sealing(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(recording.time, "monotonic", lambda: clock[0])
    target = SegmentedRecording(tmp_path / "steps_session.jsonl")
    synced = []
    original = recording.os.fsync

    def sync(fd):
        synced.append(fd)
        original(fd)

    monkeypatch.setattr(recording.os, "fsync", sync)
    target.write("first\n")
    descriptor = target.handle.fileno()
    assert synced.count(descriptor) == 1
    clock[0] += 0.1
    target.write("second\n")
    assert synced.count(descriptor) == 1
    clock[0] += 1
    target.write("third\n")
    assert synced.count(descriptor) == 2
    assert not list(target.root.glob("*.sealed"))
    target.close()


def test_live_sync_failure_stops_the_writer(tmp_path, monkeypatch):
    target = SegmentedRecording(tmp_path / "steps_session.jsonl")
    with monkeypatch.context() as patch:
        patch.setattr(
            recording.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("sync failed"))
        )
        with pytest.raises(OSError, match="sync failed"):
            target.write("event\n")
    target.close()
