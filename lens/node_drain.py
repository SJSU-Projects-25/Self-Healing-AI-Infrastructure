"""Reconcile closed node archives before finalizing the shared live run."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from lens.contracts import parse_json_object
from lens.node_monitor import completed_status, write_json
from lens.publisher import DeliveryError, exclusive_state, finalize_collection, validate_endpoint
from lens.replay import read_bounded


def read_status(shared, job, rank):
    path = shared / f"node_{rank}.json"
    if not path.exists():
        return None
    if path.is_symlink():
        raise ValueError("Node status cannot be a symbolic link")
    value = parse_json_object(read_bounded(path))
    if (
        value.get("run_id") != "gpu-job-" + job
        or type(value.get("rank")) is not int
        or value["rank"] != rank
        or type(value.get("drained")) is not bool
        or type(value.get("workload_returncode")) is not int
        or not re.fullmatch(r"[a-f0-9]{64}", value.get("archive_sha256", ""))
        or not re.fullmatch(
            rf"/tmp/lens-node-{os.getuid()}-{job}-[0-9]+-{rank}", value.get("local_root", "")
        )
    ):
        raise ValueError("Node status differs from this allocation")
    return value


def restore(archive, destination, digest, original):
    if destination.is_symlink():
        raise ValueError("Recovery directory cannot be a symbolic link")
    destination = destination.resolve()
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError("Closed node archive checksum differs")
    if destination.exists():
        if destination.is_symlink() or (destination / ".archive_hash").read_text() != digest:
            raise ValueError("Recovery directory belongs to different input")
        return destination / "node"
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + "-", dir=destination.parent))
    try:
        with tarfile.open(archive) as source:
            members = source.getmembers()
            if len(members) > 10000 or sum(m.size for m in members) > 512 * 1024 * 1024:
                raise ValueError("Node archive exceeds the recovery bound")
            for member in members:
                name = Path(member.name)
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or not name.parts
                    or name.parts[0] != "node"
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError("Unsafe node archive member")
                target = temporary / name
                if member.isdir():
                    target.mkdir(mode=0o700, parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with source.extractfile(member) as incoming, target.open("xb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing)
                    target.chmod(0o600)
        local = temporary / "node"
        final = destination / "node"
        for database, table, column in (
            ("producer.db", "files", "name"),
            ("progress.db", "cursors", "path"),
        ):
            path = local / "state" / database
            if not path.exists():
                continue
            with sqlite3.connect(path) as connection:
                for (name,) in connection.execute(f"SELECT {column} FROM {table}").fetchall():
                    if not name.startswith(original + "/"):
                        raise ValueError("Source cursor escapes the archived node directory")
                    connection.execute(
                        f"UPDATE {table} SET {column}=? WHERE {column}=?",
                        (str(final) + name[len(original) :], name),
                    )
        (temporary / ".archive_hash").write_text(digest)
        temporary.rename(destination)
        return final
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def recover(root, shared, job, rank, value, endpoint):
    destination = Path(f"/tmp/lens-recovery-{os.getuid()}-{job}-{rank}")
    with exclusive_state(destination):
        local = restore(
            shared / f"node_{rank}.tgz", destination, value["archive_sha256"], value["local_root"]
        )
        shutil.copyfile(root / "publisher_token", local / "publisher_token")
        (local / "publisher_token").chmod(0o600)
        log = shared / f"recovery_{rank}.log"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "lens.bounded_log",
                "--resume",
                "--path",
                str(log),
                "--",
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
                endpoint,
                "--state-dir",
                str(local / "state"),
                "--rolling-spool",
                "--with-training-progress",
                "--schema-version",
                "telemetry-v2",
                "--max-seconds",
                "55",
                "--grace-seconds",
                "0.5",
            ],
            check=False,
        )
        report = completed_status(log)
        if report:
            value.update(drained=True, spool=report["spool"])
            write_json(shared / f"node_{rank}.json", value)
        return value


def has_loss(value):
    return any(
        stat["records"]
        for stream in (value.get("spool") or {}).get("streams", {}).values()
        for reason, stat in stream["statistics"].items()
        if reason != "acknowledged"
    )


def watch(root, job, nodes, endpoint):
    shared = root / "results" / job
    ended = None
    next_scheduler_check = 0
    while True:
        if time.monotonic() >= next_scheduler_check:
            next_scheduler_check = time.monotonic() + 10
            try:
                result = subprocess.run(
                    ["squeue", "--noheader", "--jobs", job, "--format=%i"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0 and not result.stdout.strip() and ended is None:
                    ended = time.monotonic()
            except (OSError, subprocess.TimeoutExpired):
                pass
        if ended is not None and time.monotonic() - ended > 3600:
            print("Post-job drain deadline reached; node archives retained", flush=True)
            return 75
        values = [read_status(shared, job, rank) for rank in range(nodes)]
        if all(values):
            for rank, value in enumerate(values):
                if not value["drained"]:
                    values[rank] = recover(root, shared, job, rank, value, endpoint)
            if all(value["drained"] for value in values):
                failed = any(value["workload_returncode"] or has_loss(value) for value in values)
                state = "failed" if failed else "stopped"
                try:
                    finalize_collection(endpoint, root / "publisher_token", "gpu-job-" + job, state)
                except DeliveryError:
                    time.sleep(5)
                    continue
                write_json(
                    shared / "collection.json",
                    dict(run_id="gpu-job-" + job, collection_state=state, nodes=values),
                )
                print(
                    json.dumps(
                        {"complete": True, "run_id": "gpu-job-" + job, "collection_state": state}
                    ),
                    flush=True,
                )
                return int(failed)
        elif ended is not None and time.monotonic() - ended > 60:
            print(
                "Missing node outcome; run not finalized and local node state retained", flush=True
            )
            return 75
        time.sleep(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--nodes", type=int, choices=(1, 2), required=True)
    parser.add_argument("--endpoint", required=True)
    args = parser.parse_args(argv)
    if not args.job_id.isdecimal():
        parser.error("Use a Slurm job ID")
    validate_endpoint(args.endpoint)
    os.umask(0o077)
    with exclusive_state(args.root / "results" / (args.job_id + ".drain")):
        return watch(args.root, args.job_id, args.nodes, args.endpoint)


if __name__ == "__main__":
    raise SystemExit(main())
