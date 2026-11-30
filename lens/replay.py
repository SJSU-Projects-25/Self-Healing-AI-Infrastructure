"""Convert recorded batches into the public ingestion format without running ML."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from lens.contracts import TelemetryBatch, parse_batch
from lens.contracts.legacy import adapt_legacy_batch
from lens.contracts.telemetry import MAX_BODY_BYTES


def read_bounded(path: Path) -> bytes:
    with path.open("rb") as handle:
        body = handle.read(MAX_BODY_BYTES + 1)
    if len(body) > MAX_BODY_BYTES:
        raise ValueError(f"{path.name} exceeds the batch size limit")
    return body


def write_batch(batch: TelemetryBatch, output_dir: Path) -> Path:
    """Publish a complete file; refuse to overwrite a conflicting batch."""
    body = (batch.model_dump_json(indent=2) + "\n").encode("utf-8")
    if len(body) > MAX_BODY_BYTES:
        raise ValueError(
            "Converted batch exceeds the request limit; smaller source batches are needed"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"batch_{batch.batch_sequence:06d}.json"
    if path.exists():
        existing = parse_batch(read_bounded(path))
        if existing.identity != batch.identity or existing.payload_hash != batch.payload_hash:
            raise ValueError(f"Refusing to replace conflicting output: {path}")
        return path
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir, prefix=".batch-", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        # A hard link publishes the closed file atomically and refuses a racing overwrite.
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path, help="health-v1 file or batch directory"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cluster-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument(
        "--legacy-gpu-index", type=int, help="Known index if old batches omit GPU identity"
    )
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output_dir.resolve():
        parser.error("Input and output must be different locations")
    paths = sorted(args.input.glob("batch_*.json")) if args.input.is_dir() else [args.input]
    if not paths:
        parser.error("No batch_*.json files found")
    count = 0
    sample_count = 0
    try:
        for path in paths:
            batch = adapt_legacy_batch(
                read_bounded(path),
                cluster_id=args.cluster_id,
                job_id=args.job_id,
                legacy_gpu_index=args.legacy_gpu_index,
            )
            write_batch(batch, args.output_dir)
            count += 1
            sample_count += len(batch.samples)
        print(json.dumps({"mode": "replay", "batches": count, "samples": sample_count}))
    except (OSError, ValueError) as error:
        print(f"Replay conversion failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
