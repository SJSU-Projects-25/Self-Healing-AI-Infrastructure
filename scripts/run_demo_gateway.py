"""Finite login-node publisher for the short Slurm telemetry demo."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from lens.collection import BatchProducer
from lens.contracts import parse_batch
from lens.progress_collection import ProgressProducer
from lens.publisher import DeliveryError, Publisher, exclusive_state, finalize_collection
from lens.recording import recording_paths, retire_segments
from lens.spool import RollingSpool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--node-manifest", type=Path)
    parser.add_argument("--grace-seconds", type=float, default=2.0)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--allocation-lifetime", action="store_true")
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--max-seconds", type=int, default=240)
    parser.add_argument(
        "--state-dir", type=Path, help="Private state on approved local disk, not NFS"
    )
    parser.add_argument(
        "--rolling-spool", action="store_true", help="Expire live outbound data after one hour"
    )
    parser.add_argument("--with-training-progress", action="store_true")
    parser.add_argument(
        "--schema-version", choices=("telemetry-v1", "telemetry-v2"), default="telemetry-v1"
    )
    args = parser.parse_args()
    if not 0 <= args.grace_seconds <= 60:
        parser.error("Use a grace period between zero and 60 seconds")
    if not args.job_id.isdecimal() or not 1 <= args.nodes <= 3 or args.max_seconds < 0:
        parser.error("Use a numeric job ID, 1–3 nodes, and a nonnegative lifetime")
    if args.max_seconds == 0 and not (args.rolling_spool and args.state_dir):
        parser.error("Running until allocation completion requires --rolling-spool and --state-dir")
    run_id = args.run_id or "hpc-demo-" + args.job_id
    from pydantic import TypeAdapter

    from lens.contracts.telemetry import Identifier

    TypeAdapter(Identifier).validate_python(run_id)
    last_check, scheduler_done = 0.0, False

    def allocation_done():
        nonlocal last_check, scheduler_done
        if args.allocation_lifetime and time.monotonic() - last_check > 10:
            last_check = time.monotonic()
            try:
                result = subprocess.run(
                    ["squeue", "--noheader", "--jobs", args.job_id, "--format=%i"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired):
                return False
            if result.returncode == 0:
                scheduler_done = not result.stdout.strip()
        return scheduler_done

    os.umask(0o077)
    run = args.root / "results" / args.job_id
    state = args.state_dir or Path("/tmp") / f"lens-demo-{os.getuid()}-{args.job_id}"
    state.mkdir(mode=0o700, exist_ok=True)
    if state.is_symlink() or state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise ValueError("Demo state directory must be private and owned by this user")
    output = state / "outgoing" / "telemetry" if args.rolling_spool else run / "batches"
    progress_output = (
        state / "outgoing" / "progress" if args.rolling_spool else run / "progress_batches"
    )
    deadline = time.monotonic() + args.max_seconds if args.max_seconds else float("inf")
    while time.monotonic() < deadline:
        source_files = sorted(run.glob("source_*"))
        if len(source_files) == args.nodes:
            nodes = [path.read_text().strip() for path in source_files]
            if all(nodes):
                break
        if allocation_done():
            print("Allocation ended before sources started", file=sys.stderr)
            return 1
        time.sleep(1)
    else:
        print("No allocated sources started before the demo deadline", file=sys.stderr)
        return 1
    ranks = [
        {"rank": int(path.name.removeprefix("source_")), "node_id": path.read_text().strip()}
        for path in source_files
    ]
    if args.node_manifest:
        from lens.contracts.telemetry import RankSource
        from lens.replay import read_bounded

        ranks = [
            r.model_dump()
            for r in TypeAdapter(list[RankSource]).validate_json(read_bounded(args.node_manifest))
        ]
        if (
            not 1 <= len(ranks) <= 3
            or sorted(r["rank"] for r in ranks) != list(range(len(ranks)))
            or len({r["node_id"] for r in ranks}) != len(ranks)
            or any(
                {
                    "rank": int(path.name.removeprefix("source_")),
                    "node_id": path.read_text().strip(),
                }
                not in ranks
                for path in source_files
            )
        ):
            raise ValueError("Node source differs from the allocation manifest")
    # The provided submission script requests one P100 per node (physical index 0).
    sources = [{"node_id": node, "gpu_index": 0} for node in nodes]
    with (
        exclusive_state(state / "producer.db"),
        exclusive_state(state / "publisher.db"),
        exclusive_state(state / "progress.db"),
    ):
        producer = BatchProducer(
            state / "producer.db",
            output,
            cluster_id="sjsu",
            run_id=run_id,
            job_id=args.job_id,
            sources=sources,
            schema_version=args.schema_version,
        )
        publisher = Publisher(args.endpoint, args.root / "publisher_token", state / "publisher.db")
        progress = None
        if args.with_training_progress:
            progress = ProgressProducer(
                state / "progress.db",
                progress_output,
                cluster_id="sjsu",
                run_id=run_id,
                job_id=args.job_id,
                training_session_id=(run / "training_session_id").read_text().strip(),
                expected_ranks=ranks,
            )
        producers = [producer, progress] if progress else [producer]
        rolling = RollingSpool(producers, publisher) if args.rolling_spool else None
        retry_at, retry_delay = 0.0, 1.0
        allocation_ended = None
        try:
            while time.monotonic() < deadline:
                if rolling:
                    rolling.maintain()
                done = len(list(run.glob("COMPLETE_*"))) == args.nodes or allocation_done()
                if done and args.allocation_lifetime:
                    if allocation_ended is None:
                        allocation_ended = time.monotonic()
                    elif time.monotonic() - allocation_ended > 3600:
                        print(
                            "Post-allocation delivery deadline reached; state retained",
                            file=sys.stderr,
                        )
                        return 75
                caught_up = True
                for path in recording_paths(run, "telemetry_*.csv", rolling=bool(rolling)):
                    count = producer.read_file(path, final=done)
                    caught_up &= count < 200
                    if rolling:
                        rolling.maintain()
                producer.produce(grace_seconds=args.grace_seconds, final=done and caught_up)
                if progress:
                    for path in recording_paths(run, "steps_*.jsonl", rolling=bool(rolling)):
                        count = progress.read_file(path, final=done)
                        caught_up &= count < 500
                        if rolling:
                            rolling.maintain()
                    progress.produce(grace_seconds=args.grace_seconds, final=done and caught_up)
                pending = False
                entries = []
                for index, source in enumerate(producers):
                    limit = " LIMIT 16" if rolling else ""
                    entries.extend(
                        (row["oldest"], index, row["sequence"])
                        for row in source.connection.execute(
                            "SELECT oldest,sequence FROM outbox ORDER BY oldest,sequence" + limit
                        )
                    )
                entries.sort()
                if rolling:
                    entries = entries[:16]
                for _, index, sequence in entries:
                    if time.monotonic() < retry_at:
                        pending = True
                        break
                    source = producers[index]
                    if rolling:
                        rolling.maintain()
                    row = source.connection.execute(
                        "SELECT payload FROM outbox WHERE sequence=?", (sequence,)
                    ).fetchone()
                    if row is None:
                        continue
                    batch = parse_batch(row[0].encode())
                    try:
                        status = (
                            rolling.deliver(source, batch) if rolling else publisher.deliver(batch)
                        )
                        retry_delay = 1.0
                        if status != "already_acknowledged":
                            print(
                                json.dumps(
                                    {
                                        "batch": batch.batch_sequence,
                                        "samples": len(batch.samples)
                                        if hasattr(batch, "samples")
                                        else 0,
                                        "steps": len(batch.events)
                                        if hasattr(batch, "events")
                                        else 0,
                                        "status": status,
                                    }
                                ),
                                flush=True,
                            )
                    except DeliveryError as error:
                        if not error.retryable and not rolling:
                            raise
                        print(str(error), file=sys.stderr, flush=True)
                        pending = True
                        retry_at = time.monotonic() + retry_delay
                        retry_delay = min(60.0, retry_delay * 2)
                        break
                if rolling:
                    for source in producers:
                        retire_segments(source, run, final=done and caught_up)
                    status = rolling.maintain()
                    temporary = state / ".spool-status.tmp"
                    temporary.write_text(json.dumps(status) + "\n")
                    os.replace(temporary, state / "spool-status.json")
                    pending = any(
                        stream["pending_batches"] for stream in status["streams"].values()
                    )
                if done and caught_up and not pending:
                    failures = [
                        path.name
                        for path in run.glob("exit_code_*")
                        if path.read_text().strip() != "0"
                    ]
                    if args.allocation_lifetime:
                        if len(list(run.glob("COMPLETE_*"))) != args.nodes:
                            failures.append("missing_node_completion")
                        loss = rolling and any(
                            values["records"]
                            for stream in rolling.status()["streams"].values()
                            for reason, values in stream["statistics"].items()
                            if reason != "acknowledged"
                        )
                        try:
                            finalize_collection(
                                args.endpoint,
                                args.root / "publisher_token",
                                run_id,
                                "failed" if failures or loss else "stopped",
                            )
                        except DeliveryError:
                            time.sleep(5)
                            continue
                    print(
                        json.dumps(
                            {
                                "complete": True,
                                "run_id": run_id,
                                "sources": nodes,
                                "workload_failures": failures,
                                "state": str(state),
                                "spool": rolling.status() if rolling else None,
                            }
                        ),
                        flush=True,
                    )
                    if failures:
                        return 1
                    if rolling and any(
                        values["records"]
                        for stream in rolling.status()["streams"].values()
                        for reason, values in stream["statistics"].items()
                        if reason != "acknowledged"
                    ):
                        return 75
                    return 0
                time.sleep(1)
        finally:
            publisher.close()
            producer.close()
            if progress:
                progress.close()
    print("Demo deadline reached; inputs and local delivery state retained", file=sys.stderr)
    return 75


if __name__ == "__main__":
    raise SystemExit(main())
