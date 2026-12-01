"""Finite login-node publisher for the short Slurm telemetry demo."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from lens.collection import BatchProducer
from lens.contracts import parse_batch
from lens.progress_collection import ProgressProducer
from lens.publisher import DeliveryError, Publisher, exclusive_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--max-seconds", type=int, default=240)
    parser.add_argument("--with-training-progress", action="store_true")
    parser.add_argument(
        "--schema-version", choices=("telemetry-v1", "telemetry-v2"), default="telemetry-v1"
    )
    args = parser.parse_args()
    if not args.job_id.isdecimal() or not 1 <= args.nodes <= 3 or not 30 <= args.max_seconds <= 600:
        parser.error("Use a numeric job ID, 1–3 nodes, and a 30–600 second lifetime")
    os.umask(0o077)
    run = args.root / "results" / args.job_id
    output = run / "batches"
    state = Path("/tmp") / f"lens-demo-{os.getuid()}-{args.job_id}"
    state.mkdir(mode=0o700, exist_ok=True)
    if state.is_symlink() or state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise ValueError("Demo state directory must be private and owned by this user")
    deadline = time.monotonic() + args.max_seconds
    while time.monotonic() < deadline:
        source_files = sorted(run.glob("source_*"))
        if len(source_files) == args.nodes:
            nodes = [path.read_text().strip() for path in source_files]
            if all(nodes):
                break
        time.sleep(1)
    else:
        print("No allocated sources started before the demo deadline", file=sys.stderr)
        return 1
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
            run_id="hpc-demo-" + args.job_id,
            job_id=args.job_id,
            sources=sources,
            schema_version=args.schema_version,
        )
        publisher = Publisher(args.endpoint, args.root / "publisher_token", state / "publisher.db")
        progress = None
        if args.with_training_progress:
            progress = ProgressProducer(
                state / "progress.db",
                run / "progress_batches",
                cluster_id="sjsu",
                run_id="hpc-demo-" + args.job_id,
                job_id=args.job_id,
                training_session_id=(run / "training_session_id").read_text().strip(),
                expected_ranks=[
                    {
                        "rank": int(path.name.removeprefix("source_")),
                        "node_id": path.read_text().strip(),
                    }
                    for path in source_files
                ],
            )
        try:
            while time.monotonic() < deadline:
                done = len(list(run.glob("COMPLETE_*"))) == args.nodes
                rows = 0
                for path in sorted(run.glob("telemetry_*.csv")):
                    while True:
                        count = producer.read_file(path)
                        rows += count
                        if count < 200 or not done:
                            break
                producer.produce(final=done)
                if progress:
                    for path in sorted(run.glob("steps_*.jsonl")):
                        while True:
                            count = progress.read_file(path, final=done)
                            if count < 500 or not done:
                                break
                    progress.produce(final=done)
                pending = False
                paths = sorted(output.glob("batch_*.json")) + sorted(
                    (run / "progress_batches").glob("batch_*.json")
                )
                for path in paths:
                    batch = parse_batch(path.read_bytes())
                    try:
                        status = publisher.deliver(batch)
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
                        if not error.retryable:
                            raise
                        print(str(error), file=sys.stderr, flush=True)
                        pending = True
                        break
                if done and not pending:
                    failures = [
                        path.name
                        for path in run.glob("exit_code_*")
                        if path.read_text().strip() != "0"
                    ]
                    print(
                        json.dumps(
                            {
                                "complete": True,
                                "run_id": "hpc-demo-" + args.job_id,
                                "sources": nodes,
                                "workload_failures": failures,
                                "state": str(state),
                            }
                        ),
                        flush=True,
                    )
                    return 1 if failures else 0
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
