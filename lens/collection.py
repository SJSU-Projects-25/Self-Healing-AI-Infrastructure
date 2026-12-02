"""Journal append-only poller CSV records and publish model-free JSON batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from lens.contracts import TelemetryBatch, TelemetryBatchV2, parse_batch
from lens.contracts.telemetry import METRICS, Identifier, Source, TelemetrySample, TelemetrySampleV2
from lens.publisher import exclusive_state
from lens.recording import recording_paths
from lens.spool import Outbox


def digest(value):
    return hashlib.sha256(value).hexdigest()


def convert_row(row, *, session, sequence, job_id, include_context=False, expected_gpu_index=None):
    if row.get("job_id") != job_id:
        raise ValueError("CSV job_id differs from the configured job")
    if "collector_session_id" in row or "sample_sequence" in row:
        session = TypeAdapter(Identifier).validate_python(row["collector_session_id"])
        sequence = int(row["sample_sequence"])
    timestamp = float(row["timestamp"])
    node = TypeAdapter(Identifier).validate_python(row["node_id"])
    gpu = int(row["gpu_index"])
    unavailable = gpu == -1 and expected_gpu_index is not None
    if unavailable:
        if any(
            row.get(name, "").strip()
            for name in (
                "gpu_util_pct",
                "gpu_mem_used_mb",
                "gpu_mem_total_mb",
                "gpu_uuid",
                "gpu_model",
            )
        ):
            raise ValueError("Unknown-GPU failure row must not contain device measurements")
        # A sole declared source supplies the slot, never a fabricated GPU reading.
        gpu = expected_gpu_index
    values, quality = {}, {}
    for name in METRICS:
        raw = row.get(name, "")
        try:
            value = float(raw) if raw.strip() else None
        except (ValueError, AttributeError):
            value = None
            quality[name] = "read_error"
        if value is not None and (not math.isfinite(value) or value < 0):
            value = None
            quality[name] = "counter_reset" if name.startswith("ib_") else "read_error"
        if (gpu == -1 or unavailable) and name.startswith("gpu_"):
            value = None
            if unavailable:
                quality[name] = "read_error"
        values[name] = value
        if value is None:
            quality.setdefault(name, "not_collected")
    observed = None
    if values["ddp_step_time_ms"] is not None:
        try:
            observed = float(row["step_time_observed_at"])
            if not math.isfinite(observed) or not 0 <= observed <= timestamp:
                raise ValueError("Invalid completed-step timestamp")
        except (KeyError, ValueError):
            values["ddp_step_time_ms"] = None
            observed = None
            quality["ddp_step_time_ms"] = "not_collected"
    interval = row.get("polling_interval_actual", "")
    interval = float(interval) if interval else None
    if interval is not None and (not math.isfinite(interval) or interval <= 0):
        interval = None
    sample_id = digest(json.dumps([session, node, gpu, timestamp], allow_nan=False).encode())
    sample = {
        **values,
        "sample_id": sample_id,
        "collector_session_id": session,
        "sample_sequence": sequence,
        "timestamp": timestamp,
        "node_id": node,
        "gpu_index": gpu,
        "polling_interval_actual": interval,
        "step_time_observed_at": observed,
        "quality": quality,
    }
    if include_context:
        context = None
        if gpu != -1 and not unavailable:
            raw = row.get("gpu_mem_total_mb", "").strip()
            total, reason = None, "not_collected"
            if raw:
                try:
                    total = float(raw)
                    if (
                        not math.isfinite(total)
                        or total <= 0
                        or (
                            values["gpu_mem_used_mb"] is not None
                            and values["gpu_mem_used_mb"] > total
                        )
                    ):
                        raise ValueError("Invalid capacity")
                    reason = None
                except ValueError:
                    total, reason = None, "read_error"
            context = {
                "uuid": row.get("gpu_uuid", "").strip() or None,
                "model": row.get("gpu_model", "").strip() or None,
                "memory_total_mib": total,
                "memory_quality": reason,
            }
        sample["gpu_context"] = context
    return sample


class BatchProducer:
    def __init__(
        self,
        state: Path,
        output: Path,
        *,
        cluster_id,
        run_id,
        job_id,
        sources,
        mode="live",
        batch_seconds=5.0,
        schema_version="telemetry-v1",
    ):
        for value in (cluster_id, run_id, job_id):
            TypeAdapter(Identifier).validate_python(value)
        if not 0.1 <= batch_seconds <= 60:
            raise ValueError("Batch size must be between 0.1 and 60 seconds")
        expected = sorted(
            (Source.model_validate(s).model_dump() for s in sources),
            key=lambda s: (s["node_id"], s["gpu_index"]),
        )
        if not 1 <= len(expected) <= 256 or len(
            {(s["node_id"], s["gpu_index"]) for s in expected}
        ) != len(expected):
            raise ValueError("Supply 1 to 256 distinct expected sources")
        self.output = output
        if schema_version not in ("telemetry-v1", "telemetry-v2"):
            raise ValueError("Unsupported telemetry schema")
        self.schema_version = schema_version
        self.config = {
            "cluster_id": cluster_id,
            "run_id": run_id,
            "job_id": job_id,
            "sources": expected,
            "mode": mode,
            "batch_seconds": batch_seconds,
        }
        # Existing V1 state must remain restart-compatible.
        if schema_version != "telemetry-v1":
            self.config["schema_version"] = schema_version
        self.connection = sqlite3.connect(state)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS manifest(config TEXT NOT NULL, session TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS files(name TEXT PRIMARY KEY, offset INTEGER NOT NULL,
                sequence INTEGER NOT NULL, header TEXT NOT NULL, anchor_size INTEGER NOT NULL,
                anchor_hash TEXT NOT NULL, tail_hash TEXT NOT NULL, session TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY, timestamp REAL NOT NULL,
                payload TEXT NOT NULL, batched INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS pending_samples ON samples(batched,timestamp,id);
            CREATE TABLE IF NOT EXISTS outbox(sequence INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        """)
        saved = self.connection.execute("SELECT * FROM manifest").fetchone()
        encoded = json.dumps(self.config, sort_keys=True)
        if saved is None:
            with self.connection:
                self.connection.execute(
                    "INSERT INTO manifest VALUES (?, ?)", (encoded, str(uuid4()))
                )
            saved = self.connection.execute("SELECT * FROM manifest").fetchone()
        elif saved["config"] != encoded:
            self.connection.close()
            raise ValueError("State belongs to different run/source settings; use a new state file")
        self.session = saved["session"]
        self.outbox = Outbox(self.connection, self.output, "samples")

    def close(self):
        self.connection.close()

    def read_file(self, path: Path, *, max_rows=200, final=False):
        name = str(path.resolve())
        saved = self.connection.execute("SELECT * FROM files WHERE name=?", (name,)).fetchone()
        with path.open("rb") as handle, self.connection:
            if saved:
                if os.fstat(handle.fileno()).st_size < saved["offset"]:
                    raise ValueError(
                        "Source CSV was truncated; keep this state and start a new run"
                    )
                if digest(handle.read(saved["anchor_size"])) != saved["anchor_hash"]:
                    raise ValueError("Source CSV prefix changed; refusing to reuse its session")
                handle.seek(max(0, saved["offset"] - 256))
                if digest(handle.read(min(256, saved["offset"]))) != saved["tail_hash"]:
                    raise ValueError("Source CSV changed before the saved cursor")
                handle.seek(saved["offset"])
                header, sequence, session = (
                    json.loads(saved["header"]),
                    saved["sequence"],
                    saved["session"],
                )
            else:
                line = handle.readline(65_537)
                if not line.endswith(b"\n"):
                    if len(line) > 65_536:
                        raise ValueError("CSV header exceeds size limit")
                    return 0
                header = next(csv.reader([line.decode("utf-8").strip()]))
                if not {"timestamp", "node_id", "job_id", "gpu_index"} <= set(header) or len(
                    set(header)
                ) != len(header):
                    raise ValueError("Unsupported or duplicate CSV header")
                sequence, session = 0, "csv-" + str(uuid4())
            count = 0
            for _ in range(max_rows):
                offset = handle.tell()
                line = handle.readline(65_537)
                if len(line) > 65_536:
                    raise ValueError("CSV record exceeds size limit")
                if not line.endswith(b"\n"):
                    if line and final:
                        raise ValueError("Stopped CSV writer left an incomplete record")
                    handle.seek(offset)
                    break
                values = next(csv.reader([line.decode("utf-8").strip()]))
                if len(values) != len(header):
                    raise ValueError("Complete CSV row has the wrong number of fields")
                row = dict(zip(header, values, strict=True))
                declared = [
                    source["gpu_index"]
                    for source in self.config["sources"]
                    if source["node_id"] == row["node_id"]
                ]
                expected_gpu = declared[0] if len(declared) == 1 and declared[0] >= 0 else None
                sample = convert_row(
                    row,
                    session=session,
                    sequence=sequence,
                    job_id=self.config["job_id"],
                    include_context=self.schema_version == "telemetry-v2",
                    expected_gpu_index=expected_gpu,
                )
                # Use the public contract before committing a source cursor.
                sample_type = (
                    TelemetrySampleV2 if self.schema_version == "telemetry-v2" else TelemetrySample
                )
                sample = sample_type.model_validate(sample).model_dump(mode="json")
                if {
                    "node_id": sample["node_id"],
                    "gpu_index": sample["gpu_index"],
                } not in self.config["sources"]:
                    raise ValueError("CSV contains an unexpected node/GPU")
                payload = json.dumps(sample, sort_keys=True, allow_nan=False)
                previous = self.connection.execute(
                    "SELECT payload FROM samples WHERE id=?", (sample["sample_id"],)
                ).fetchone()
                if previous is not None and previous["payload"] != payload:
                    raise ValueError("Repeated source observation has conflicting contents")
                self.connection.execute(
                    "INSERT OR IGNORE INTO samples(id,timestamp,payload,queued_at) VALUES (?,?,?,?)",
                    (sample["sample_id"], sample["timestamp"], payload, time.time()),
                )
                sequence += 1
                count += 1
            offset = handle.tell()
            handle.seek(0)
            anchor_size = min(offset, 4096)
            anchor_hash = digest(handle.read(anchor_size))
            handle.seek(max(0, offset - 256))
            tail_hash = digest(handle.read(min(256, offset)))
            self.connection.execute(
                "INSERT OR REPLACE INTO files VALUES (?,?,?,?,?,?,?,?)",
                (
                    name,
                    offset,
                    sequence,
                    json.dumps(header),
                    anchor_size,
                    anchor_hash,
                    tail_hash,
                    session,
                ),
            )
        return count

    def produce(self, *, now=None, grace_seconds=2.0, final=False):
        now = time.time() if now is None else now
        width = self.config["batch_seconds"]
        watermark = math.floor((now - grace_seconds) / width) * width
        count = 0
        with self.connection:
            while True:
                rows = self.connection.execute(
                    "SELECT * FROM samples WHERE batched=0 AND (? OR timestamp<?) ORDER BY timestamp,id LIMIT 100",
                    (final, watermark),
                ).fetchall()
                if not rows:
                    break
                start = math.floor(rows[0]["timestamp"] / width) * width
                rows = [row for row in rows if row["timestamp"] < start + width]
                sequence = self.outbox.next_sequence()
                samples = [json.loads(row["payload"]) for row in rows]
                present = {(s["node_id"], s["gpu_index"]) for s in samples}
                batch_type = (
                    TelemetryBatchV2 if self.schema_version == "telemetry-v2" else TelemetryBatch
                )
                batch = batch_type.model_validate(
                    {
                        "schema_version": self.schema_version,
                        "mode": self.config["mode"],
                        "cluster_id": self.config["cluster_id"],
                        "run_id": self.config["run_id"],
                        "job_id": self.config["job_id"],
                        "producer_id": "csv-batcher",
                        "producer_session_id": self.session,
                        "batch_sequence": sequence,
                        "created_at": now,
                        "window_start": start,
                        "window_end": start + width,
                        "final": False,
                        "expected_sources": self.config["sources"],
                        "source_status": [
                            {
                                **s,
                                "status": "partial"
                                if (s["node_id"], s["gpu_index"]) in present
                                else "missing",
                            }
                            for s in self.config["sources"]
                        ],
                        "samples": samples,
                    }
                )
                self.outbox.append(batch)
                self.connection.executemany(
                    "UPDATE samples SET batched=1 WHERE id=?", [(r["id"],) for r in rows]
                )
                count += 1
            if final and count:
                last = self.connection.execute(
                    "SELECT * FROM outbox ORDER BY sequence DESC LIMIT 1"
                ).fetchone()
                batch = parse_batch(last["payload"].encode()).model_copy(update={"final": True})
                self.connection.execute(
                    "UPDATE outbox SET payload=?,bytes=? WHERE sequence=?",
                    (batch.model_dump_json(), self.outbox.metadata(batch)[3], last["sequence"]),
                )
        self.reconcile()
        return count

    def reconcile(self):
        self.outbox.reconcile()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--state", type=Path, required=True, help="SQLite state on local disk, not NFS"
    )
    parser.add_argument("--cluster-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Expected node_id:gpu_index; repeat per source",
    )
    parser.add_argument("--mode", choices=("live", "replay"), default="live")
    parser.add_argument(
        "--schema-version", choices=("telemetry-v1", "telemetry-v2"), default="telemetry-v1"
    )
    parser.add_argument("--batch-seconds", type=float, default=5.0)
    parser.add_argument("--grace-seconds", type=float, default=2.0)
    parser.add_argument(
        "--once", action="store_true", help="Read a completed recording and flush its final window"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.grace_seconds <= 60:
        parser.error("grace-seconds must be between zero and 60")
    os.umask(0o077)
    producer = None
    try:
        sources = [
            {"node_id": value.rsplit(":", 1)[0], "gpu_index": int(value.rsplit(":", 1)[1])}
            for value in args.source
        ]
        with exclusive_state(args.state):
            producer = BatchProducer(
                args.state,
                args.output_dir,
                cluster_id=args.cluster_id,
                run_id=args.run_id,
                job_id=args.job_id,
                sources=sources,
                mode=args.mode,
                batch_seconds=args.batch_seconds,
                schema_version=args.schema_version,
            )
            if any(
                Path(row[0]).parent != args.run_dir.resolve()
                for row in producer.connection.execute("SELECT name FROM files")
            ):
                raise ValueError("State contains CSVs from another input directory")
            while True:
                # Stop before consuming more source data when local state grows too large.
                # Raw CSVs and completed batches remain available for recovery.
                pages = producer.connection.execute("PRAGMA page_count").fetchone()[0]
                page_size = producer.connection.execute("PRAGMA page_size").fetchone()[0]
                if pages * page_size * 2 > 256 * 1024 * 1024:
                    raise ValueError(
                        "Demo state/spool budget reached; retain inputs and archive this run"
                    )
                files = recording_paths(args.run_dir, "telemetry_*.csv", rolling=False)
                if len(files) > 256:
                    raise ValueError("Too many input files")
                total = 0
                for path in files:
                    while True:
                        read = producer.read_file(path, final=args.once)
                        total += read
                        if not args.once or read < 200:
                            break
                produced = producer.produce(grace_seconds=args.grace_seconds, final=args.once)
                if total or produced:
                    print(json.dumps({"rows": total, "batches": produced}), flush=True)
                if args.once:
                    return 0
                time.sleep(0.5)
    except KeyboardInterrupt:
        # Leave unclosed windows durable; finalize only after the collector ends.
        return 0
    except (OSError, ValueError, sqlite3.Error, IndexError) as error:
        print(f"Batch production stopped: {error}", file=sys.stderr)
        return 1
    finally:
        if producer:
            producer.close()


if __name__ == "__main__":
    raise SystemExit(main())
