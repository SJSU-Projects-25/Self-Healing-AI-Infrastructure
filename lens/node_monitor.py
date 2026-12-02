"""Publish allocation-local recordings through the existing private API route."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from lens.publisher import validate_endpoint
from lens.recording import sync_directory


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def allocation_ranks():
    names = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_NODELIST"]], text=True
    ).splitlines()
    ranks = [{"rank": rank, "node_id": socket.getfqdn(name)} for rank, name in enumerate(names)]
    rank = int(os.environ["SLURM_PROCID"])
    if (
        not 0 <= rank < len(ranks)
        or len(ranks) != int(os.environ["SLURM_NTASKS"])
        or not 1 <= len(ranks) <= 2
        or ranks[rank]["node_id"] != socket.gethostname()
    ):
        raise ValueError("Allocation placement does not match the local hostname")
    return ranks, rank


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def forward(endpoint, relay, port=None):
    parsed = urlsplit(validate_endpoint(endpoint))
    if parsed.scheme == "https":
        return endpoint, None
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,252}", relay):
        raise ValueError("Use a verified SSH relay hostname")
    if port is None:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
    process = subprocess.Popen(
        [
            "ssh",
            "-N",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oExitOnForwardFailure=yes",
            "-oConnectTimeout=5",
            "-oServerAliveInterval=15",
            "-oServerAliveCountMax=2",
            "-L",
            f"127.0.0.1:{port}:127.0.0.1:{parsed.port or 80}",
            relay,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(30):
            if process.poll() is not None:
                raise OSError("Private SSH route could not start")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    return f"http://127.0.0.1:{port}/api/v1/batches", process
            except OSError:
                time.sleep(0.2)
        raise OSError("Private SSH listener did not start")
    except BaseException:
        stop(process)
        raise


def completed_status(path):
    if path.exists():
        for line in reversed(path.read_text().splitlines()):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict) and value.get("complete") is True:
                return value
    return None


def archive(local, destination):
    temporary = destination.with_suffix(".tmp")
    with tarfile.open(temporary, "w:gz", compresslevel=1) as output:
        output.add(
            local,
            arcname="node",
            filter=lambda info: None if Path(info.name).name == "publisher_token" else info,
        )
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(destination)
    sync_directory(destination.parent)
    with destination.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(root, shared, endpoint, relay, command):
    ranks, rank = allocation_ranks()
    job = os.environ["SLURM_JOB_ID"]
    if not job.isdecimal():
        raise ValueError("Use a Slurm job ID")
    session = os.environ["LENS_TRAINING_SESSION_ID"]
    local = Path(
        f"/tmp/lens-node-{os.getuid()}-{job}-{os.environ.get('SLURM_RESTART_COUNT', '0')}-{rank}"
    )
    local = local.resolve()
    local.mkdir(mode=0o700, parents=False, exist_ok=False)
    out = local / "results" / job
    out.mkdir(parents=True)
    state = local / "state"
    state.mkdir(mode=0o700)
    shutil.copyfile(root / "publisher_token", local / "publisher_token")
    (local / "publisher_token").chmod(0o600)
    write_json(local / "nodes.json", ranks)
    (out / f"source_{rank}").write_text(socket.gethostname())
    (out / "training_session_id").write_text(session)
    env = {**os.environ, "LENS_PROGRESS_DIR": str(out), "LENS_ROLLING_RECORDINGS": "1"}
    poller = workload = gateway = tunnel = None
    result, drained = 1, False

    def child(log, argv):
        return subprocess.Popen(
            [sys.executable, "-m", "lens.bounded_log", "--path", str(out / log), "--", *argv],
            env=env,
        )

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        routed, tunnel = forward(endpoint, relay)
        gateway = child(
            "gateway.log",
            [
                sys.executable,
                "-u",
                str(root / "scripts/run_demo_gateway.py"),
                "--root",
                str(local),
                "--job-id",
                job,
                "--run-id",
                "gpu-job-" + job,
                "--nodes",
                "1",
                "--node-manifest",
                str(local / "nodes.json"),
                "--endpoint",
                routed,
                "--state-dir",
                str(state),
                "--rolling-spool",
                "--with-training-progress",
                "--schema-version",
                "telemetry-v2",
                "--grace-seconds",
                "0.5",
                "--max-seconds",
                "0",
            ],
        )
        poller = child(
            "poller.log",
            [
                sys.executable,
                "-u",
                str(root / "src/telemetry_poller.py"),
                "--output-dir",
                str(out),
                "--interval",
                "0.5",
                "--duration",
                "0",
            ],
        )
        workload = child("training.log", command)
        retry_route_at = 0
        while workload.poll() is None:
            if gateway.poll() is not None or poller.poll() is not None:
                raise RuntimeError("Node collector stopped before training")
            if (
                tunnel is not None
                and tunnel.poll() is not None
                and time.monotonic() >= retry_route_at
            ):
                retry_route_at = time.monotonic() + 2
                try:
                    _, tunnel = forward(endpoint, relay, port=urlsplit(routed).port)
                except OSError:
                    pass
            time.sleep(0.25)
        result = workload.returncode
    except SystemExit as error:
        result = int(error.code)
    except Exception as error:
        print(f"Node monitoring stopped: {type(error).__name__}", flush=True)
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        stop(workload)
        stop(poller)
        (out / f"exit_code_{socket.gethostname()}").write_text(str(result))
        (out / f"COMPLETE_{socket.gethostname()}").touch()
        if gateway is not None:
            try:
                gateway.wait(timeout=30)
                drained = completed_status(out / "gateway.log") is not None
            except subprocess.TimeoutExpired:
                pass
        stop(gateway)
        stop(tunnel)
        try:
            digest = archive(local, shared / f"node_{rank}.tgz")
            write_json(
                shared / f"node_{rank}.json",
                dict(
                    run_id="gpu-job-" + job,
                    rank=rank,
                    node_id=socket.gethostname(),
                    local_root=str(local),
                    archive_sha256=digest,
                    drained=drained,
                    workload_returncode=result,
                    spool=json.loads((state / "spool-status.json").read_text())
                    if (state / "spool-status.json").exists()
                    else None,
                ),
            )
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return result if result else 0 if drained else 75


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--shared-output", required=True, type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--relay", default="coe-hpc2")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a training command after --")
    os.umask(0o077)
    return run(args.root, args.shared_output, args.endpoint, args.relay, command)


if __name__ == "__main__":
    raise SystemExit(main())
