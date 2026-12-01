import csv
import json
import sqlite3

import pytest

from lens.collection import BatchProducer
from lens.contracts import parse_batch
from lens.progress_collection import ProgressProducer
from lens.publisher import DeliveryError, Publisher
from lens.spool import Outbox, RollingSpool
from tests.test_publisher import receipt


def telemetry(tmp_path, times):
    path = tmp_path / "telemetry_g8.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "node_id", "job_id", "gpu_index", "gpu_util_pct"])
        writer.writerows([[time, "g8", "42", 0, 90] for time in times])
    return path


def producer(tmp_path):
    return BatchProducer(
        tmp_path / "producer.db",
        tmp_path / "out",
        cluster_id="sjsu",
        run_id="rolling",
        job_id="42",
        sources=[{"node_id": "g8", "gpu_index": 0}],
    )


def publisher(tmp_path, send=None):
    token = tmp_path / "token"
    token.write_text("x" * 43)
    return Publisher(
        "https://example.test/api/v1/batches",
        token,
        tmp_path / "publisher.db",
        send=send or (lambda endpoint, token, batch: receipt(batch)),
    )


def queued(source):
    return [
        parse_batch(row[0].encode())
        for row in source.connection.execute("SELECT payload FROM outbox ORDER BY sequence")
    ]


def test_ack_cleanup_survives_restart_and_never_reuses_sequence(tmp_path):
    path = telemetry(tmp_path, [100.5])
    first, sender = producer(tmp_path), publisher(tmp_path)
    spool = RollingSpool([first], sender)
    first.read_file(path)
    first.produce(now=110)
    batch = queued(first)[0]
    assert spool.deliver(first, batch) == "accepted"
    assert not list(first.output.glob("batch_*.json"))
    assert first.connection.execute("SELECT count(*) FROM samples").fetchone()[0] == 0
    assert sender.connection.execute("SELECT count(*) FROM acknowledgements").fetchone()[0] == 0
    session = first.session
    first.close()
    with path.open("a") as handle:
        handle.write("111.5,g8,42,0,90\n")
    second = producer(tmp_path)
    RollingSpool([second], sender)
    assert second.session == session
    assert second.read_file(path) == 1
    second.produce(now=120)
    assert queued(second)[0].batch_sequence == 2
    assert queued(second)[0].samples[0].sample_sequence == 1
    assert second.outbox.stats()["acknowledged"]["records"] == 1
    second.close()
    sender.close()


def test_outage_expires_old_data_keeps_latest_and_reports_loss(tmp_path):
    def offline(*args):
        raise DeliveryError("offline", retryable=True)

    source, sender = producer(tmp_path), publisher(tmp_path, offline)
    spool = RollingSpool([source], sender)
    path = telemetry(tmp_path, [100.5, 3700.5])
    source.read_file(path)
    source.produce(now=3710)
    with pytest.raises(DeliveryError):
        spool.deliver(source, queued(source)[0])
    assert len(queued(source)) == 2
    status = spool.maintain(now=3710)
    assert [b.samples[0].timestamp for b in queued(source)] == [3700.5]
    assert source.outbox.stats()["age"]["records"] == 1
    assert source.outbox.stats()["age"]["oldest"] == 100.5
    assert status["streams"][source.session]["pending_batches"] == 1
    source.reconcile()
    assert len(list(source.output.glob("batch_*.json"))) == 1
    sender.send = lambda endpoint, token, batch: receipt(batch, "duplicate")
    spool.deliver(source, queued(source)[0])
    assert not queued(source)
    assert path.exists()
    source.close()
    sender.close()


@pytest.mark.parametrize("reason", ["age", "acknowledged"])
def test_crash_after_retirement_commit_cannot_resurrect_file(tmp_path, monkeypatch, reason):
    source, sender = producer(tmp_path), publisher(tmp_path)
    spool = RollingSpool([source], sender)
    path = telemetry(tmp_path, [100.5])
    source.read_file(path)
    source.produce(now=110)
    batch = queued(source)[0]
    with monkeypatch.context() as scoped:
        scoped.setattr(
            source.outbox, "clean_files", lambda: (_ for _ in ()).throw(OSError("crash"))
        )
        with pytest.raises(OSError):
            if reason == "acknowledged":
                spool.deliver(source, batch)
            else:
                source.outbox.retire(batch.batch_sequence, reason)
    assert len(list(source.output.glob("batch_*.json"))) == 1
    assert not queued(source)
    source.close()
    restarted = producer(tmp_path)
    RollingSpool([restarted], sender)
    restarted.reconcile()
    assert not list(restarted.output.glob("batch_*.json"))
    assert restarted.read_file(path) == 0
    assert restarted.outbox.stats()[reason]["records"] == 1
    restarted.close()
    sender.close()


def test_saved_receipt_wins_over_expiry_after_crash(tmp_path):
    source, sender = producer(tmp_path), publisher(tmp_path)
    path = telemetry(tmp_path, [100.5])
    source.read_file(path)
    source.produce(now=110)
    sender.deliver(queued(source)[0])
    source.close()
    restarted = producer(tmp_path)
    spool = RollingSpool([restarted], sender)
    spool.maintain(now=5000)
    assert restarted.outbox.stats()["acknowledged"]["records"] == 1
    assert "age" not in restarted.outbox.stats()
    assert not queued(restarted)
    restarted.close()
    sender.close()


def test_byte_limit_drops_oldest_then_collection_continues(tmp_path):
    source, sender = producer(tmp_path), publisher(tmp_path)
    spool = RollingSpool([source], sender)
    path = telemetry(tmp_path, [100.5 + 5 * i for i in range(50)])
    source.read_file(path)
    source.produce(now=400)
    previous_size = spool.size()
    spool.max_bytes = previous_size // 2
    status = spool.maintain(now=400)
    remaining = queued(source)
    assert status["bytes"] <= spool.max_bytes
    assert remaining and remaining[0].samples[0].timestamp > 100.5
    assert remaining[-1].samples[0].timestamp == 345.5
    assert source.outbox.stats()["capacity"]["records"] > 0
    with path.open("a") as handle:
        handle.write("401.5,g8,42,0,90\n")
    source.read_file(path)
    source.produce(now=410)
    spool.maintain(now=410)
    assert queued(source)[-1].batch_sequence == 51
    assert spool.size() <= spool.max_bytes
    source.close()
    sender.close()


def test_pending_rows_expire_without_becoming_batches(tmp_path):
    source, sender = producer(tmp_path), publisher(tmp_path)
    spool = RollingSpool([source], sender)
    source.read_file(telemetry(tmp_path, [100.5]))
    spool.maintain(now=4000)
    assert source.produce(now=4000) == 0
    assert source.outbox.stats()["age"]["records"] == 1
    source.close()
    sender.close()


def test_progress_and_telemetry_share_budget_and_cleanup(tmp_path, progress_payload):
    source, sender = producer(tmp_path), publisher(tmp_path)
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
    config["mode"] = "live"
    steps = ProgressProducer(tmp_path / "progress.db", tmp_path / "steps-out", **config)
    row = {
        **progress_payload["events"][0],
        "job_id": config["job_id"],
        "training_session_id": config["training_session_id"],
        "world_size": 2,
    }
    path = tmp_path / "steps_rank0.jsonl"
    path.write_text(json.dumps(row) + "\n")
    steps.read_file(path)
    steps.produce(now=110, final=True)
    spool = RollingSpool([source, steps], sender)
    spool.deliver(steps, queued(steps)[0])
    assert not list(steps.output.glob("batch_*.json"))
    assert steps.connection.execute("SELECT count(*) FROM events").fetchone()[0] == 0
    assert spool.status()["streams"][steps.session]["statistics"]["acknowledged"]["records"] == 1
    source.close()
    steps.close()
    sender.close()


def test_legacy_outbox_migration_preserves_sequence(tmp_path, batch_payload):
    connection = sqlite3.connect(tmp_path / "legacy.db")
    connection.row_factory = sqlite3.Row
    connection.execute("CREATE TABLE outbox(sequence INTEGER PRIMARY KEY,payload TEXT NOT NULL)")
    batch_payload["batch_sequence"] = 9
    batch = parse_batch(json.dumps(batch_payload).encode())
    connection.execute("INSERT INTO outbox VALUES (?,?)", (9, batch.model_dump_json()))
    connection.commit()
    queue = Outbox(connection, tmp_path / "legacy-out", "samples")
    with connection:
        assert queue.next_sequence() == 10
    assert connection.execute("SELECT records FROM outbox").fetchone()[0] == len(batch.samples)
    connection.close()


def test_rolling_refuses_replay_archives(tmp_path):
    source, sender = producer(tmp_path), publisher(tmp_path)
    source.config["mode"] = "replay"
    with pytest.raises(ValueError, match="only for live"):
        RollingSpool([source], sender)
    source.close()
    sender.close()


def test_lost_reply_restart_retries_same_identity_then_cleans(tmp_path):
    stored = set()

    def send(endpoint, token, batch):
        if batch.payload_hash not in stored:
            stored.add(batch.payload_hash)
            raise DeliveryError("reply lost after commit", retryable=True)
        return receipt(batch, "duplicate")

    source, sender = producer(tmp_path), publisher(tmp_path, send)
    spool = RollingSpool([source], sender)
    source.read_file(telemetry(tmp_path, [100.5]))
    source.produce(now=110)
    original = queued(source)[0]
    with pytest.raises(DeliveryError):
        spool.deliver(source, original)
    source.close()
    sender.close()
    restarted, sender = producer(tmp_path), publisher(tmp_path, send)
    spool = RollingSpool([restarted], sender)
    batch = queued(restarted)[0]
    assert batch.identity == original.identity and batch.payload_hash == original.payload_hash
    assert spool.deliver(restarted, batch) == "duplicate"
    assert len(stored) == 1 and not list(restarted.output.glob("batch_*.json"))
    restarted.close()
    sender.close()


@pytest.mark.parametrize("batched", [False, True])
def test_future_measurement_still_expires_by_local_queue_age(tmp_path, monkeypatch, batched):
    import lens.collection as collection

    monkeypatch.setattr(collection.time, "time", lambda: 100)
    source, sender = producer(tmp_path), publisher(tmp_path)
    spool = RollingSpool([source], sender)
    source.read_file(telemetry(tmp_path, [10000]))
    assert source.produce(now=110, final=batched) == int(batched)
    spool.maintain(now=3711)
    assert source.produce(now=20000) == 0
    assert source.outbox.stats()["age"]["records"] == 1
    source.close()
    sender.close()


def test_crash_after_unlink_does_not_resurrect_acknowledged_payload(tmp_path, monkeypatch):
    import lens.spool as module

    source, sender = producer(tmp_path), publisher(tmp_path)
    spool = RollingSpool([source], sender)
    source.read_file(telemetry(tmp_path, [100.5]))
    source.produce(now=110)
    with monkeypatch.context() as scoped:
        scoped.setattr(module.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            spool.deliver(source, queued(source)[0])
    assert not list(source.output.glob("batch_*.json"))
    source.close()
    restarted = producer(tmp_path)
    RollingSpool([restarted], sender)
    restarted.reconcile()
    assert not list(restarted.output.glob("batch_*.json"))
    assert restarted.outbox.stats()["acknowledged"]["records"] == 1
    restarted.close()
    sender.close()
