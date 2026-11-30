"""Run the existing full replay in a temporary directory and check reference counts."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lens.contracts import parse_batch
from lens.replay import main as convert_replay

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="lens-baseline-") as directory:
        subprocess.run(
            [
                sys.executable,
                "src/live_replay.py",
                "--run-dir",
                "data/Label2/label2_extensive_90538",
                "--output-dir",
                directory,
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            check=True,
            timeout=180,
        )
        with (Path(directory) / "live_predictions.csv").open(newline="") as handle:
            states = Counter(row["predicted_state"] for row in csv.DictReader(handle))
        expected = {"healthy": 946, "ib_contention": 494}
        if states != expected:
            raise RuntimeError(f"Legacy replay changed: expected {expected}, got {dict(states)}")
        print("Legacy replay baseline matches:", dict(states))
        converted = Path(directory) / "converted"
        arguments = [
            "--input",
            directory,
            "--output-dir",
            str(converted),
            "--cluster-id",
            "sjsu",
            "--job-id",
            "90538",
            "--legacy-gpu-index",
            "0",
        ]
        if convert_replay(arguments) != 0:
            raise RuntimeError("Legacy batch conversion failed")
        samples = set()
        for path in converted.glob("batch_*.json"):
            batch = parse_batch(path.read_bytes())
            samples.update(sample.sample_id for sample in batch.samples)
        if len(samples) != 1440:
            raise RuntimeError(
                f"Conversion changed sample identities: {len(samples)} unique samples"
            )
        if convert_replay(arguments) != 0:
            raise RuntimeError("Repeating a completed conversion failed")
        print("Replay conversion preserves 1,440 distinct samples and accepts repeated imports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
