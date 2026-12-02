"""Forward completed batches and retain acknowledgements across restarts."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from lens.contracts import BatchReceipt, parse_batch, parse_json_object
from lens.contracts.legacy import adapt_legacy_batch
from lens.replay import read_bounded


class DeliveryError(RuntimeError):
    def __init__(self, message, *, retryable=False):
        super().__init__(message)
        self.retryable = retryable


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@contextmanager
def exclusive_state(path: Path):
    """One process owns a local state file; never run SQLite state on NFS."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (path.parent / (path.name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another process owns this state file") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate_endpoint(value, *, path="/api/v1/batches"):
    parsed = urlsplit(value)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
        raise ValueError("Endpoint must be a URL without credentials, query, or fragment")
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    ):
        raise ValueError("Use HTTPS, or HTTP on loopback for local development")
    if parsed.path.rstrip("/") != path:
        raise ValueError(f"Endpoint path must be {path}")
    return value.rstrip("/")


def post_batch(endpoint, token, batch, *, timeout=15):
    body = batch.model_dump_json().encode()
    request = Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "User-Agent": "LENS-publisher/0.1",
            "ngrok-skip-browser-warning": "1",
        },
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=timeout) as response:
            status = response.status
            payload = response.read(16_385)
    except HTTPError as error:
        status = error.code
        error.close()
        if status in (401, 403):
            raise DeliveryError("Publisher credential rejected; delivery paused") from None
        raise DeliveryError(
            f"API returned HTTP {status}", retryable=status in (408, 429) or status >= 500
        ) from None
    except (URLError, TimeoutError, OSError):
        raise DeliveryError("Endpoint unreachable; batch retained", retryable=True) from None
    try:
        if status not in (200, 202) or len(payload) > 16_384:
            raise ValueError("Unexpected response")
        receipt = BatchReceipt.model_validate(parse_json_object(payload))
        if not receipt.matches(batch) or receipt.status != (
            "accepted" if status == 202 else "duplicate"
        ):
            raise ValueError("Receipt identity/hash/status mismatch")
    except ValueError:
        raise DeliveryError("No matching durable receipt; batch retained", retryable=True) from None
    return receipt


def finalize_collection(endpoint, token_file, run_id, state):
    from urllib.parse import quote

    token = token_file.read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise ValueError("Invalid publisher token file")
    base = validate_endpoint(endpoint).removesuffix("/batches")
    request = Request(
        base + "/runs/" + quote(run_id, safe="") + "/collection",
        data=json.dumps({"state": state}).encode(),
        method="POST",
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=15) as response:
            result = json.loads(response.read(4097))
            if response.status != 200 or result != {"run_id": run_id, "collection_state": state}:
                raise ValueError("Unexpected collection receipt")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        raise DeliveryError(
            "Collection finalization not acknowledged; retrying", retryable=True
        ) from None


class Publisher:
    def __init__(self, endpoint, token_file: Path, state: Path, *, send=post_batch):
        self.endpoint = validate_endpoint(endpoint)
        self.token_file = token_file
        self.send = send
        self.connection = sqlite3.connect(state)
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS acknowledgements (
            endpoint TEXT NOT NULL, identity TEXT NOT NULL, payload_hash TEXT NOT NULL,
            receipt TEXT NOT NULL, PRIMARY KEY(endpoint, identity))""")
        self.connection.commit()

    def close(self):
        self.connection.close()

    def deliver(self, batch):
        identity = json.dumps(batch.identity.model_dump(), sort_keys=True)
        previous = self.connection.execute(
            "SELECT payload_hash FROM acknowledgements WHERE endpoint=? AND identity=?",
            (self.endpoint, identity),
        ).fetchone()
        if previous:
            if previous[0] != batch.payload_hash:
                raise DeliveryError("Acknowledged batch identity now has different content")
            return "already_acknowledged"
        token = self.token_file.read_text().strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
            raise ValueError("Invalid publisher token file")
        receipt = self.send(self.endpoint, token, batch)
        # A crash before this local commit safely repeats the remote POST.
        with self.connection:
            self.connection.execute(
                "INSERT INTO acknowledgements VALUES (?, ?, ?, ?)",
                (
                    self.endpoint,
                    identity,
                    batch.payload_hash,
                    receipt.model_dump_json(),
                ),
            )
        return receipt.status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path, help="Local filesystem SQLite ledger")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--legacy-cluster-id")
    parser.add_argument("--legacy-job-id")
    parser.add_argument("--legacy-gpu-index", type=int)
    args = parser.parse_args(argv)
    if (args.legacy_cluster_id or args.legacy_job_id) and not args.once:
        parser.error("Legacy files must be finalized; use --once after their writer stops")
    if not 0.1 <= args.poll_seconds <= 60:
        parser.error("poll-seconds must be between 0.1 and 60")
    os.umask(0o077)
    publisher = None
    try:
        with exclusive_state(args.state):
            publisher = Publisher(args.endpoint, args.token_file, args.state)
            delay = args.poll_seconds
            while True:
                retry = False
                paths = (
                    sorted(args.input.glob("batch_*.json")) if args.input.is_dir() else [args.input]
                )
                for path in paths:
                    body = read_bounded(path)
                    if args.legacy_cluster_id or args.legacy_job_id:
                        if not args.legacy_cluster_id or not args.legacy_job_id:
                            raise ValueError("Legacy delivery requires both cluster and job IDs")
                        batch = adapt_legacy_batch(
                            body,
                            cluster_id=args.legacy_cluster_id,
                            job_id=args.legacy_job_id,
                            legacy_gpu_index=args.legacy_gpu_index,
                        )
                    else:
                        batch = parse_batch(body)
                    try:
                        status = publisher.deliver(batch)
                        if status != "already_acknowledged":
                            print(
                                json.dumps(
                                    {
                                        "batch": path.name,
                                        "run_id": batch.run_id,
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
                        print(str(error), file=sys.stderr, flush=True)
                        if not error.retryable:
                            return 1
                        retry = True
                        break
                if args.once:
                    return 75 if retry else 0
                time.sleep(delay)
                delay = min(60.0, delay * 2) if retry else args.poll_seconds
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, sqlite3.Error) as error:
        # Do not print token contents, HTTP response bodies, or connection exceptions.
        print(
            f"Publisher stopped ({type(error).__name__}); check input, token file, and state",
            file=sys.stderr,
        )
        return 1
    finally:
        if publisher is not None:
            publisher.close()


if __name__ == "__main__":
    raise SystemExit(main())
