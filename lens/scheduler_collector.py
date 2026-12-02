"""Publish ordinary-account Slurm snapshots with a bounded, durable local outbox."""

import argparse
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from lens.contracts.scheduler import SchedulerSnapshot
from lens.publisher import DeliveryError, NoRedirect, exclusive_state, validate_endpoint
from lens.scheduler import collect


class Outbox:
    def __init__(self, path, *, payload_budget=8 * 1024 * 1024):
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA auto_vacuum=FULL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS pending (id INTEGER PRIMARY KEY AUTOINCREMENT, observed REAL NOT NULL, enqueued REAL NOT NULL, payload TEXT NOT NULL)"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)"
        )
        self.connection.execute("INSERT OR IGNORE INTO counters VALUES ('dropped',0)")
        self.connection.commit()
        self.payload_budget = payload_budget

    def maintain(self, now):
        with self.connection:
            rows = self.connection.execute(
                "SELECT id,observed,enqueued,length(CAST(payload AS BLOB)) FROM pending ORDER BY id"
            ).fetchall()
            size = sum(row[3] for row in rows)
            for row in rows:
                if row[1] >= now - 3600 and row[2] >= now - 3600 and size <= self.payload_budget:
                    continue
                self.connection.execute("DELETE FROM pending WHERE id=?", (row[0],))
                self.connection.execute("UPDATE counters SET value=value+1 WHERE name='dropped'")
                size -= row[3]

    @property
    def dropped(self):
        return self.connection.execute(
            "SELECT value FROM counters WHERE name='dropped'"
        ).fetchone()[0]

    def enqueue(self, snapshot, now):
        snapshot = snapshot.model_copy(update={"dropped_snapshots": self.dropped})
        payload = snapshot.model_dump_json()
        if len(payload.encode()) > 1_048_576:
            raise ValueError("Scheduler snapshot exceeds request limit")
        with self.connection:
            self.connection.execute(
                "INSERT INTO pending(observed,enqueued,payload) VALUES(?,?,?)",
                (snapshot.observed_at, now, payload),
            )
        self.maintain(now)

    def deliver_once(self, endpoint, token_file, *, send=None):
        row = self.connection.execute(
            "SELECT id,payload FROM pending ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            return False
        snapshot = SchedulerSnapshot.model_validate_json(row[1])
        (send or publish)(endpoint, token_file, snapshot)
        with self.connection:
            self.connection.execute("DELETE FROM pending WHERE id=?", (row[0],))
        return True

    def close(self):
        self.connection.close()


def publish(endpoint, token_file, snapshot):
    endpoint = validate_endpoint(endpoint, path="/api/v1/scheduler")
    token = Path(token_file).read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise ValueError("Invalid publisher token file")
    request = Request(
        endpoint,
        data=snapshot.model_dump_json().encode(),
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=15) as response:
            raw = response.read(4097)
            if len(raw) > 4096 or response.status != 200:
                raise ValueError("Invalid scheduler receipt")
            receipt = json.loads(raw)
        if receipt != {
            "cluster_id": snapshot.cluster_id,
            "snapshot_id": snapshot.snapshot_id,
            "payload_hash": snapshot.payload_hash,
            "status": receipt.get("status"),
        } or receipt.get("status") not in ("accepted", "duplicate", "superseded"):
            raise ValueError("Scheduler receipt does not match")
    except HTTPError as error:
        status = error.code
        error.close()
        raise DeliveryError(
            f"Scheduler API returned HTTP {status}", retryable=status >= 500 or status in (408, 429)
        ) from None
    except (URLError, OSError, TimeoutError, ValueError, AttributeError):
        raise DeliveryError(
            "Scheduler receipt unavailable; snapshot retained", retryable=True
        ) from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-id", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--hostname-suffix")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 30 <= args.interval <= 300:
        parser.error("Scheduler polling interval must be 30–300 seconds")
    validate_endpoint(args.endpoint, path="/api/v1/scheduler")
    os.umask(0o077)
    args.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = args.state_dir.stat()
    if args.state_dir.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Use a private owned state directory on local disk, not NFS")
    path = args.state_dir / "scheduler.db"
    if path.is_symlink() or (path.exists() and path.stat().st_size > 16 * 1024 * 1024):
        raise ValueError("Invalid or oversized scheduler state")
    with exclusive_state(path):
        outbox = Outbox(path)
        next_poll = retry_at = 0.0
        try:
            while True:
                now = time.time()
                outbox.maintain(now)
                if time.monotonic() >= next_poll:
                    try:
                        snapshot = collect(
                            cluster_id=args.cluster_id,
                            observed_at=now,
                            hostname_suffix=args.hostname_suffix,
                        )
                        outbox.enqueue(snapshot, time.time())
                        print(
                            json.dumps(
                                {
                                    "collected_nodes": len(snapshot.nodes),
                                    "dropped_snapshots": outbox.dropped,
                                }
                            ),
                            flush=True,
                        )
                    except Exception as error:
                        print(json.dumps({"collection_error": type(error).__name__}), flush=True)
                        if args.once:
                            return 1
                    next_poll = time.monotonic() + args.interval
                if time.monotonic() >= retry_at:
                    try:
                        for _ in range(8):
                            if not outbox.deliver_once(args.endpoint, args.token_file):
                                break
                        if args.once:
                            return (
                                0
                                if not outbox.connection.execute(
                                    "SELECT 1 FROM pending LIMIT 1"
                                ).fetchone()
                                else 75
                            )
                    except (DeliveryError, ValueError, OSError) as error:
                        print(json.dumps({"delivery_error": type(error).__name__}), flush=True)
                        if args.once:
                            return 75
                        retry_at = time.monotonic() + 60
                time.sleep(1)
        except KeyboardInterrupt:
            return 0
        finally:
            outbox.close()


if __name__ == "__main__":
    raise SystemExit(main())
