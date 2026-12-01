"""Journal complete step JSONL records and atomically publish progress batches."""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from uuid import uuid4

from lens.contracts import TrainingProgressBatch, parse_batch, parse_json_object
from lens.contracts.telemetry import CompletedStep
from lens.publisher import exclusive_state
from lens.replay import read_bounded, write_batch


def _hash(value):
    return hashlib.sha256(value).hexdigest()


class ProgressProducer:
    def __init__(
        self,
        state,
        output,
        *,
        cluster_id,
        run_id,
        job_id,
        training_session_id,
        expected_ranks,
        mode="live",
    ):
        self.output = Path(output)
        self.config = {
            "cluster_id": cluster_id,
            "run_id": run_id,
            "job_id": job_id,
            "training_session_id": training_session_id,
            "expected_ranks": expected_ranks,
            "mode": mode,
        }
        self.connection = sqlite3.connect(state)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript("""
          CREATE TABLE IF NOT EXISTS manifest(config TEXT NOT NULL,session TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS cursors(path TEXT PRIMARY KEY,offset INTEGER NOT NULL,
            anchor_size INTEGER NOT NULL,anchor TEXT NOT NULL,tail TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY,completed_at REAL NOT NULL,
            payload TEXT NOT NULL,batched INTEGER NOT NULL DEFAULT 0);
          CREATE INDEX IF NOT EXISTS pending_events ON events(batched,completed_at,id);
          CREATE TABLE IF NOT EXISTS outbox(sequence INTEGER PRIMARY KEY,payload TEXT NOT NULL);
        """)
        encoded = json.dumps(self.config, sort_keys=True)
        saved = self.connection.execute("SELECT * FROM manifest").fetchone()
        if saved is None:
            with self.connection:
                self.connection.execute(
                    "INSERT INTO manifest VALUES (?,?)", (encoded, str(uuid4()))
                )
            saved = self.connection.execute("SELECT * FROM manifest").fetchone()
        if saved["config"] != encoded:
            self.close()
            raise ValueError("Progress state belongs to different run/session/rank settings")
        self.session = saved["session"]

    def close(self):
        self.connection.close()

    def read_file(self, path, *, max_rows=500, final=False):
        path = Path(path)
        name = str(path.resolve())
        saved = self.connection.execute("SELECT * FROM cursors WHERE path=?", (name,)).fetchone()
        pages = self.connection.execute("PRAGMA page_count").fetchone()[0]
        page_size = self.connection.execute("PRAGMA page_size").fetchone()[0]
        if pages * page_size * 2 > 256 * 1024 * 1024:
            raise ValueError("Progress demo spool budget reached; retain raw inputs")
        count = 0
        with path.open("rb") as handle, self.connection:
            if saved:
                if os.fstat(handle.fileno()).st_size < saved["offset"]:
                    raise ValueError("Step source was truncated")
                if _hash(handle.read(saved["anchor_size"])) != saved["anchor"]:
                    raise ValueError("Step source prefix changed")
                handle.seek(max(0, saved["offset"] - 256))
                if _hash(handle.read(min(256, saved["offset"]))) != saved["tail"]:
                    raise ValueError("Step source changed before the saved cursor")
                handle.seek(saved["offset"])
            for _ in range(max_rows):
                offset = handle.tell()
                line = handle.readline(65537)
                if len(line) > 65536:
                    raise ValueError("Step record exceeds size limit")
                if not line.endswith(b"\n"):
                    if line and final:
                        raise ValueError(
                            "Stopped step writer left an incomplete record; retain and inspect its source"
                        )
                    handle.seek(offset)
                    break
                row = parse_json_object(line)
                if (
                    row.pop("job_id", None) != self.config["job_id"]
                    or row.pop("training_session_id", None) != self.config["training_session_id"]
                ):
                    raise ValueError("Step source belongs to another job/session")
                world_size = row.pop("world_size", None)
                if type(world_size) is not int or world_size != len(self.config["expected_ranks"]):
                    raise ValueError("Step world size differs from the declared allocation")
                event = CompletedStep.model_validate(row)
                if {"rank": event.rank, "node_id": event.node_id} not in self.config[
                    "expected_ranks"
                ]:
                    raise ValueError("Unexpected training rank/node")
                payload = event.model_dump_json()
                previous = self.connection.execute(
                    "SELECT payload FROM events WHERE id=?", (event.event_id,)
                ).fetchone()
                if previous and previous["payload"] != payload:
                    raise ValueError("Conflicting completed step identity")
                self.connection.execute(
                    "INSERT OR IGNORE INTO events(id,completed_at,payload) VALUES (?,?,?)",
                    (event.event_id, event.completed_at, payload),
                )
                count += 1
            offset = handle.tell()
            handle.seek(0)
            anchor_size = min(offset, 4096)
            anchor = _hash(handle.read(anchor_size))
            handle.seek(max(0, offset - 256))
            tail = _hash(handle.read(min(256, offset)))
            self.connection.execute(
                "INSERT OR REPLACE INTO cursors VALUES (?,?,?,?,?)",
                (name, offset, anchor_size, anchor, tail),
            )
        return count

    def produce(self, *, now=None, final=False):
        now = time.time() if now is None else now
        watermark = math.floor((now - 2) / 5) * 5
        count = 0
        with self.connection:
            while True:
                rows = self.connection.execute(
                    "SELECT * FROM events WHERE batched=0 AND (? OR completed_at<?) ORDER BY completed_at,id LIMIT 100",
                    (final, watermark),
                ).fetchall()
                if not rows:
                    break
                start = math.floor(rows[0]["completed_at"] / 5) * 5
                rows = [row for row in rows if row["completed_at"] < start + 5]
                sequence = self.connection.execute(
                    "SELECT coalesce(max(sequence),0)+1 FROM outbox"
                ).fetchone()[0]
                remaining = self.connection.execute(
                    "SELECT count(*) FROM events WHERE batched=0"
                ).fetchone()[0]
                batch = TrainingProgressBatch(
                    **self.config,
                    schema_version="training-progress-v1",
                    producer_id="step-batcher",
                    producer_session_id=self.session,
                    batch_sequence=sequence,
                    created_at=now,
                    window_start=start,
                    window_end=start + 5,
                    final=final and remaining == len(rows),
                    events=[json.loads(row["payload"]) for row in rows],
                )
                self.connection.execute(
                    "INSERT INTO outbox VALUES (?,?)", (sequence, batch.model_dump_json())
                )
                self.connection.executemany(
                    "UPDATE events SET batched=1 WHERE id=?", [(row["id"],) for row in rows]
                )
                count += 1
        # Reconcile the durable outbox even if a previous process died before file publication.
        for row in self.connection.execute("SELECT payload FROM outbox ORDER BY sequence"):
            write_batch(parse_batch(row["payload"].encode()), self.output)
        return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSON cluster/run/job/session/expected_ranks/mode config",
    )
    parser.add_argument(
        "--once", action="store_true", help="Only after the step writers have stopped"
    )
    args = parser.parse_args(argv)
    os.umask(0o077)
    config = parse_json_object(read_bounded(args.manifest))
    with exclusive_state(args.state):
        producer = ProgressProducer(args.state, args.output_dir, **config)
        try:
            while True:
                rows = 0
                paths = sorted(args.run_dir.glob("steps_*.jsonl"))
                if len(paths) > 256:
                    raise ValueError("Too many step source files")
                for path in paths:
                    while True:
                        count = producer.read_file(path, final=args.once)
                        rows += count
                        if not args.once or count < 500:
                            break
                batches = producer.produce(final=args.once)
                if rows or batches:
                    print(json.dumps({"steps": rows, "batches": batches}), flush=True)
                if args.once:
                    return 0
                time.sleep(1)
        finally:
            producer.close()


if __name__ == "__main__":
    raise SystemExit(main())
