import io
import json
import os
import shutil
import socket
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

from lens.contracts import BatchReceipt, parse_batch
from lens.node_drain import restore
from lens.node_monitor import archive


def test_closed_archive_excludes_credentials_and_restore_rebases_durable_cursors(tmp_path):
    import sqlite3

    local = tmp_path / "local"
    (local / "state").mkdir(parents=True)
    (local / "publisher_token").write_text("do-not-copy-this")
    with sqlite3.connect(local / "state/producer.db") as c:
        c.execute("CREATE TABLE files(name TEXT PRIMARY KEY,offset INTEGER)")
        c.execute("INSERT INTO files VALUES (?,42)", (str(local / "results/42/raw.csv"),))
    package = tmp_path / "node.tgz"
    digest = archive(local, package)
    with tarfile.open(package) as t:
        assert not any(Path(m.name).name == "publisher_token" for m in t)
    recovered = restore(package, tmp_path / "recovered", digest, str(local))
    with sqlite3.connect(recovered / "state/producer.db") as c:
        assert c.execute("SELECT * FROM files").fetchone() == (
            str(recovered / "results/42/raw.csv"),
            42,
        )
    assert restore(package, tmp_path / "recovered", digest, str(local)) == recovered
    with pytest.raises(ValueError, match="checksum"):
        restore(package, tmp_path / "other", "0" * 64, str(local))


def test_restore_rejects_archive_traversal_and_links(tmp_path):
    import hashlib

    for name in ("node/../../escape", "node/link"):
        path = tmp_path / "bad.tgz"
        with tarfile.open(path, "w:gz") as t:
            info = tarfile.TarInfo(name)
            if name.endswith("link"):
                info.type, info.linkname = tarfile.SYMTYPE, "/outside"
                t.addfile(info)
            else:
                info.size = 1
                t.addfile(info, io.BytesIO(b"x"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(ValueError, match="Unsafe"):
            restore(path, tmp_path / "restored", digest, "/tmp/original")
    assert not (tmp_path / "escape").exists()


def test_node_local_pipeline_retries_and_drains_before_archiving(tmp_path, monkeypatch):
    from lens import node_monitor

    project = Path(__file__).parents[1]
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    (root / "src").mkdir()
    shutil.copyfile(project / "scripts/run_demo_gateway.py", root / "scripts/run_demo_gateway.py")
    (root / "publisher_token").write_text("x" * 43)
    (root / "src/telemetry_poller.py").write_text("""import argparse,csv,os,signal,socket,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("--output-dir");args,_=p.parse_known_args()
signal.signal(signal.SIGTERM,lambda *_:exit(0))
f=(Path(args.output_dir)/"telemetry_test.csv").open("w",buffering=1)
w=csv.writer(f);w.writerow(["timestamp","node_id","job_id","gpu_index","gpu_util_pct","gpu_mem_used_mb"])
while True:
 w.writerow([time.time(),socket.gethostname(),os.environ["SLURM_JOB_ID"],0,90,1024]);f.flush();time.sleep(.05)
""")
    received = {}
    requests = []

    class API(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            batch = parse_batch(self.rfile.read(int(self.headers["Content-Length"])))
            key = batch.identity.model_dump_json()
            if key in received:
                assert received[key].payload_hash == batch.payload_hash
            received[key] = batch
            requests.append(key)
            if len(requests) == 1:
                self.send_response(503)
                self.end_headers()
                return
            receipt = BatchReceipt(
                **batch.identity.model_dump(),
                persisted=True,
                status="accepted",
                payload_hash=batch.payload_hash,
                received_at=time.time(),
            )
            self.send_response(202)
            self.end_headers()
            self.wfile.write(receipt.model_dump_json().encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), API)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    endpoint = f"http://127.0.0.1:{server.server_port}/api/v1/batches"
    job = str(uuid4().int % 10**10)
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("LENS_TRAINING_SESSION_ID", "training-test")
    monkeypatch.setenv("PYTHONPATH", str(project))
    monkeypatch.setattr(
        node_monitor,
        "allocation_ranks",
        lambda: ([{"rank": 0, "node_id": socket.gethostname()}], 0),
    )
    monkeypatch.setattr(node_monitor, "forward", lambda endpoint, relay: (endpoint, None))
    shared = tmp_path / "shared"
    shared.mkdir()
    local = Path(f"/tmp/lens-node-{os.getuid()}-{job}-0-0")
    training = """import os,time
from training_progress import ProgressRecorder
r=ProgressRecorder(os.environ["LENS_PROGRESS_DIR"],job_id=os.environ["SLURM_JOB_ID"],session_id="training-test",rank=0,world_size=1,device_index=0,synchronize=lambda:None,timing_method="cpu-wall-v1",rolling=True)
for i in range(1,21):
 with r.step(i,1):time.sleep(.02)
r.close()
"""
    monkeypatch.setenv("PYTHONPATH", str(project) + os.pathsep + str(project / "src"))
    try:
        assert (
            node_monitor.run(root, shared, endpoint, "unused", [sys.executable, "-c", training])
            == 0
        )
        status = json.loads((shared / "node_0.json").read_text())
        assert status["drained"] and status["workload_returncode"] == 0
        assert all(s["pending_batches"] == 0 for s in status["spool"]["streams"].values())
        assert len(requests) > len(received)
        steps = [e.event_id for b in received.values() if hasattr(b, "events") for e in b.events]
        samples = [
            s.sample_id for b in received.values() if hasattr(b, "samples") for s in b.samples
        ]
        assert len(steps) == len(set(steps)) == 20
        assert samples
        with tarfile.open(shared / "node_0.tgz") as t:
            assert not any(Path(m.name).name == "publisher_token" for m in t)
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
        if local.exists():
            shutil.rmtree(local)


@pytest.mark.parametrize("loss", [False, True])
def test_run_finalization_waits_for_every_node_recovery(tmp_path, monkeypatch, loss):
    from types import SimpleNamespace

    from lens import node_drain

    shared = tmp_path / "results/42"
    shared.mkdir(parents=True)
    values = [
        dict(drained=True, workload_returncode=0, spool={"streams": {}}),
        dict(drained=False, workload_returncode=0, spool={"streams": {}}),
    ]
    if loss:
        values[0]["spool"]["streams"]["source"] = {"statistics": {"age": {"records": 1}}}
    recovered = []

    def recover(*args):
        recovered.append(args[3])
        values[1]["drained"] = True
        return values[1]

    finalized = []

    def finalize(endpoint, token, job, state):
        assert recovered == [1] and all(v["drained"] for v in values)
        finalized.append(state)

    monkeypatch.setattr(
        node_drain.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="42")
    )
    monkeypatch.setattr(node_drain, "read_status", lambda shared, job, rank: values[rank])
    monkeypatch.setattr(node_drain, "recover", recover)
    monkeypatch.setattr(node_drain, "finalize_collection", finalize)
    assert node_drain.watch(tmp_path, "42", 2, "https://example.test/api/v1/batches") == int(loss)
    assert finalized == ["failed" if loss else "stopped"]


def test_archived_pending_batches_recover_with_original_identities(tmp_path, monkeypatch):
    from contextlib import redirect_stdout
    from types import SimpleNamespace

    from lens import node_drain
    from lens.collection import BatchProducer
    from lens.publisher import Publisher
    from scripts import run_demo_gateway
    from tests.test_collection import write_csv
    from tests.test_publisher import receipt

    job = str(uuid4().int % 10**10)
    root = tmp_path / "deployment"
    shared = root / "results" / job
    shared.mkdir(parents=True)
    (root / "publisher_token").write_text("x" * 43)
    original = tmp_path / "original"
    run = original / "results" / job
    run.mkdir(parents=True)
    state = original / "state"
    state.mkdir()
    (run / "source_0").write_text("g8")
    (run / "training_session_id").write_text("training-test")
    (run / "COMPLETE_g8").touch()
    (run / "exit_code_g8").write_text("0")
    (original / "nodes.json").write_text(json.dumps([{"rank": 0, "node_id": "g8"}]))
    source = run / "telemetry_g8.csv"
    now = time.time() - 4
    write_csv(source, [[now + i * 0.1, "g8", job, 0, 90, 1024] for i in range(30)])
    producer = BatchProducer(
        state / "producer.db",
        state / "outgoing/telemetry",
        cluster_id="sjsu",
        run_id="gpu-job-" + job,
        job_id=job,
        sources=[{"node_id": "g8", "gpu_index": 0}],
        schema_version="telemetry-v2",
    )
    producer.read_file(source, final=True)
    producer.produce(final=True)
    expected = [
        parse_batch(row[0].encode()).identity.model_dump()
        for row in producer.connection.execute("SELECT payload FROM outbox ORDER BY sequence")
    ]
    producer.close()
    digest = archive(original, shared / "node_0.tgz")
    value = dict(archive_sha256=digest, local_root=str(original), drained=False)
    sent = []

    def send(endpoint, token, batch):
        sent.append(batch.identity.model_dump())
        return receipt(batch)

    monkeypatch.setattr(
        run_demo_gateway,
        "Publisher",
        lambda endpoint, token, path: Publisher(endpoint, token, path, send=send),
    )

    def invoke(argv, **kwargs):
        path = Path(argv[argv.index("--path") + 1])
        monkeypatch.setattr(sys, "argv", ["gateway", *argv[argv.index("--root") :]])
        with path.open("a") as output, redirect_stdout(output):
            result = run_demo_gateway.main()
        return SimpleNamespace(returncode=result)

    monkeypatch.setattr(node_drain.subprocess, "run", invoke)
    recovered = Path(f"/tmp/lens-recovery-{os.getuid()}-{job}-0")
    try:
        result = node_drain.recover(
            root, shared, job, 0, value, "https://example.test/api/v1/batches"
        )
        assert result["drained"] and sent == expected
        node_drain.recover(root, shared, job, 0, value, "https://example.test/api/v1/batches")
        assert sent == expected
    finally:
        if recovered.exists():
            shutil.rmtree(recovered)
        recovered.with_suffix(".lock").unlink(missing_ok=True)
