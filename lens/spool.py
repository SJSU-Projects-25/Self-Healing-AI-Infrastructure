"""Retire owned outboxes durably and bound the live outbound buffer."""

import json
import os
import time
from pathlib import Path

from lens.contracts import BatchReceipt, parse_batch
from lens.replay import read_bounded, write_batch


def compact_on_delete(connection):
    if connection.execute("PRAGMA auto_vacuum").fetchone()[0] != 1:
        connection.execute("PRAGMA auto_vacuum=FULL")
        connection.execute("VACUUM")


def database_bytes(connection):
    return (
        connection.execute("PRAGMA page_count").fetchone()[0]
        * connection.execute("PRAGMA page_size").fetchone()[0]
    )


class Outbox:
    def __init__(self, connection, output, records):
        if records not in ("samples", "events"):
            raise ValueError("Unsupported outbox records")
        self.connection, self.output, self.records = connection, output, records
        self.timestamp = "timestamp" if records == "samples" else "completed_at"
        self.retention_enabled = False
        self._verified = {}
        columns = {row[1] for row in connection.execute("PRAGMA table_info(outbox)")}
        with connection:
            for name, kind in (
                ("oldest", "REAL"),
                ("newest", "REAL"),
                ("records", "INTEGER"),
                ("bytes", "INTEGER"),
                ("queued_at", "REAL"),
            ):
                if name not in columns:
                    connection.execute(f"ALTER TABLE outbox ADD COLUMN {name} {kind}")
            connection.executescript("""
                CREATE INDEX IF NOT EXISTS outbox_age ON outbox(oldest,sequence);
                CREATE TABLE IF NOT EXISTS outbox_sequence (
                    id INTEGER PRIMARY KEY CHECK(id=1), next_value INTEGER NOT NULL);
                INSERT OR IGNORE INTO outbox_sequence
                    SELECT 1, coalesce(max(sequence),0)+1 FROM outbox;
                CREATE TABLE IF NOT EXISTS retired_files(
                    sequence INTEGER PRIMARY KEY, payload_hash TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS spool_stats (
                    reason TEXT PRIMARY KEY CHECK(reason IN ('acknowledged','age','capacity')),
                    batches INTEGER NOT NULL, records INTEGER NOT NULL,
                    oldest REAL NOT NULL, newest REAL NOT NULL);
            """)
            record_columns = {row[1] for row in connection.execute(f"PRAGMA table_info({records})")}
            if record_columns and "queued_at" not in record_columns:
                connection.execute(f"ALTER TABLE {records} ADD COLUMN queued_at REAL")
                connection.execute(
                    f"UPDATE {records} SET queued_at=min({self.timestamp},?)", (time.time(),)
                )
            for row in connection.execute(
                "SELECT * FROM outbox WHERE oldest IS NULL OR queued_at IS NULL"
            ).fetchall():
                batch = parse_batch(row["payload"].encode())
                connection.execute(
                    "UPDATE outbox SET oldest=?,newest=?,records=?,bytes=?,queued_at=? WHERE sequence=?",
                    (*self.metadata(batch), row["sequence"]),
                )

    def metadata(self, batch):
        records = batch.samples if self.records == "samples" else batch.events
        times = [getattr(record, self.timestamp) for record in records]
        return (
            min(times),
            max(times),
            len(records),
            len(batch.model_dump_json(indent=2).encode()) + 1,
            batch.created_at,
        )

    def next_sequence(self):
        value = self.connection.execute("SELECT next_value FROM outbox_sequence").fetchone()[0]
        if value >= 2**63 - 1:
            raise ValueError("Producer sequence exhausted; start a new session")
        self.connection.execute("UPDATE outbox_sequence SET next_value=?", (value + 1,))
        return value

    def append(self, batch):
        self.connection.execute(
            "INSERT INTO outbox(sequence,payload,oldest,newest,records,bytes,queued_at) VALUES (?,?,?,?,?,?,?)",
            (batch.batch_sequence, batch.model_dump_json(), *self.metadata(batch)),
        )

    def _count(self, reason, batches, records, oldest, newest):
        self.connection.execute(
            """INSERT INTO spool_stats VALUES (?,?,?,?,?) ON CONFLICT(reason) DO UPDATE SET
                batches=batches+excluded.batches, records=records+excluded.records,
                oldest=min(oldest,excluded.oldest), newest=max(newest,excluded.newest)""",
            (reason, batches, records, oldest, newest),
        )

    def clean_files(self):
        rows = self.connection.execute("SELECT sequence,payload_hash FROM retired_files").fetchall()
        if not rows:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        for row in rows:
            path = self.output / f"batch_{row[0]:06d}.json"
            if path.is_symlink():
                raise ValueError("Retired output must not be a symbolic link")
            if path.exists() and parse_batch(read_bounded(path)).payload_hash != row[1]:
                raise ValueError("Retired output has conflicting contents; file retained")
            path.unlink(missing_ok=True)
            self._verified.pop(row[0], None)
        descriptor = os.open(self.output, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        with self.connection:
            self.connection.executemany(
                "DELETE FROM retired_files WHERE sequence=?", [(row[0],) for row in rows]
            )

    def retire(self, sequence, reason):
        with self.connection:
            row = self.connection.execute(
                "SELECT * FROM outbox WHERE sequence=?", (sequence,)
            ).fetchone()
            if row is None:
                return
            batch = parse_batch(row["payload"].encode())
            records = batch.samples if self.records == "samples" else batch.events
            key = "sample_id" if self.records == "samples" else "event_id"
            self.connection.executemany(
                f"DELETE FROM {self.records} WHERE id=? AND batched=1",
                [(getattr(record, key),) for record in records],
            )
            self._count(reason, 1, row["records"], row["oldest"], row["newest"])
            self.connection.execute(
                "INSERT INTO retired_files VALUES (?,?)", (sequence, batch.payload_hash)
            )
            self.connection.execute("DELETE FROM outbox WHERE sequence=?", (sequence,))
        # The tombstone survives a crash until both unlink and directory sync finish.
        self.clean_files()

    def discard_pending(self, reason, *, before=None, limit=100):
        with self.connection:
            rows = self.connection.execute(
                f"SELECT id,{self.timestamp} FROM {self.records} WHERE batched=0 "
                f"AND (? IS NULL OR {self.timestamp}<? OR queued_at<?) "
                f"ORDER BY {self.timestamp},id LIMIT ?",
                (before, before, before, limit),
            ).fetchall()
            if rows:
                self.connection.executemany(
                    f"DELETE FROM {self.records} WHERE id=?", [(row[0],) for row in rows]
                )
                self._count(reason, 0, len(rows), rows[0][1], rows[-1][1])
        return len(rows)

    def reconcile(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.clean_files()
        for row in self.connection.execute("SELECT * FROM outbox ORDER BY sequence"):
            path = self.output / f"batch_{row['sequence']:06d}.json"
            stat = path.stat() if path.exists() else None
            signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat else None
            if signature is None or self._verified.get(row["sequence"]) != signature:
                write_batch(parse_batch(row["payload"].encode()), self.output)
                stat = path.stat()
                self._verified[row["sequence"]] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        descriptor = os.open(self.output, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def size(self):
        return (
            database_bytes(self.connection)
            + self.connection.execute("SELECT coalesce(sum(bytes),0) FROM outbox").fetchone()[0]
        )

    def stats(self):
        return {
            row["reason"]: {key: row[key] for key in ("batches", "records", "oldest", "newest")}
            for row in self.connection.execute("SELECT * FROM spool_stats")
        }


class RollingSpool:
    def __init__(self, producers, publisher, *, max_age=3600, max_bytes=256 * 1024 * 1024):
        if not 0 < max_age <= 3600 or max_bytes <= 0:
            raise ValueError("Use a positive spool budget and at most one hour of retention")
        if any(producer.config["mode"] != "live" for producer in producers):
            raise ValueError("Rolling retention is only for live outbound data")
        self.producers, self.publisher = producers, publisher
        self.queues = [producer.outbox for producer in producers]
        self.max_age, self.max_bytes = max_age, max_bytes
        for queue in self.queues:
            state = Path(queue.connection.execute("PRAGMA database_list").fetchone()[2]).parent
            if (
                queue.output.resolve() == state.resolve()
                or not queue.output.resolve().is_relative_to(state.resolve())
            ):
                raise ValueError(
                    "Rolling output must be a dedicated directory beside its local state"
                )
            compact_on_delete(queue.connection)
            queue.clean_files()
            queue.retention_enabled = True
        compact_on_delete(publisher.connection)
        self.clean_receipts()

    def clean_receipts(self):
        sessions = {producer.session: producer.outbox for producer in self.producers}
        for endpoint, identity, payload_hash, receipt_json in self.publisher.connection.execute(
            "SELECT endpoint,identity,payload_hash,receipt FROM acknowledgements"
        ).fetchall():
            value = json.loads(identity)
            queue = sessions.get(value.get("producer_session_id"))
            if queue is None:
                continue
            row = queue.connection.execute(
                "SELECT payload FROM outbox WHERE sequence=?", (value["batch_sequence"],)
            ).fetchone()
            if row and endpoint == self.publisher.endpoint:
                batch = parse_batch(row[0].encode())
                receipt = BatchReceipt.model_validate_json(receipt_json)
                if payload_hash != batch.payload_hash or not receipt.matches(batch):
                    raise ValueError("Saved receipt conflicts with its pending batch")
                queue.retire(value["batch_sequence"], "acknowledged")
                row = None
            if row is None:
                with self.publisher.connection:
                    self.publisher.connection.execute(
                        "DELETE FROM acknowledgements WHERE endpoint=? AND identity=?",
                        (endpoint, identity),
                    )

    def size(self):
        return sum(queue.size() for queue in self.queues) + database_bytes(
            self.publisher.connection
        )

    def maintain(self, *, now=None):
        now = time.time() if now is None else now
        self.clean_receipts()
        for queue in self.queues:
            queue.clean_files()
            while queue.discard_pending("age", before=now - self.max_age):
                pass
            for row in queue.connection.execute(
                "SELECT sequence FROM outbox WHERE oldest<? OR queued_at<? ORDER BY oldest,sequence",
                (now - self.max_age, now - self.max_age),
            ).fetchall():
                queue.retire(row[0], "age")
        while self.size() > self.max_bytes:
            candidates = []
            for index, queue in enumerate(self.queues):
                row = queue.connection.execute(
                    "SELECT oldest,sequence FROM outbox ORDER BY oldest,sequence LIMIT 1"
                ).fetchone()
                if row:
                    candidates.append((row[0], index, 1, row[1]))
                row = queue.connection.execute(
                    f"SELECT min({queue.timestamp}) FROM {queue.records} WHERE batched=0"
                ).fetchone()
                if row[0] is not None:
                    candidates.append((row[0], index, 0, 0))
            if candidates:
                _, index, batched, sequence = min(candidates)
                if batched:
                    self.queues[index].retire(sequence, "capacity")
                else:
                    self.queues[index].discard_pending("capacity", limit=1)
            else:
                raise ValueError("Spool budget is smaller than its cursor/identity state")
        return self.status()

    def status(self):
        return {
            "bytes": self.size(),
            "max_bytes": self.max_bytes,
            "max_age_seconds": self.max_age,
            "streams": {
                producer.session: {
                    "run_id": producer.config["run_id"],
                    "pending_batches": producer.connection.execute(
                        "SELECT count(*) FROM outbox"
                    ).fetchone()[0],
                    "statistics": producer.outbox.stats(),
                }
                for producer in self.producers
            },
        }

    def deliver(self, producer, batch):
        status = self.publisher.deliver(batch)
        producer.outbox.retire(batch.batch_sequence, "acknowledged")
        self.clean_receipts()
        return status
