"""Bound opt-in raw recordings without overwriting unread source segments."""

import errno
import json
import os
import shutil
import time
from pathlib import Path
from uuid import uuid4

RAW_CURSORS = {
    "samples": ("SELECT name,offset FROM files", "DELETE FROM files WHERE name=?"),
    "events": ("SELECT path,offset FROM cursors", "DELETE FROM cursors WHERE path=?"),
}


def recording_paths(run, pattern, *, rolling):
    if not rolling and any(run.glob(pattern + ".segments")):
        raise ValueError("Managed recordings require the rolling gateway")
    paths = list(run.glob(pattern))
    if rolling:
        segments = list(run.glob(pattern + ".segments/*" + Path(pattern).suffix))
        if any(path.is_symlink() or path.parent.is_symlink() for path in segments):
            raise ValueError("Managed recordings must not be symbolic links")
        paths.extend(segments)
    return sorted(paths)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class SegmentedRecording:
    """Seal immutable segments; stop on quota rather than discard unread records."""

    def __init__(
        self,
        path,
        *,
        header="",
        segment_bytes=4 * 1024 * 1024,
        max_segments=16,
        segment_seconds=60,
        min_free_bytes=64 * 1024 * 1024,
    ):
        if (
            segment_bytes <= len(header.encode())
            or max_segments < 1
            or segment_seconds <= 0
            or min_free_bytes < 0
        ):
            raise ValueError("Invalid recording budget")
        path = Path(path)
        self.root = path.with_name(path.name + ".segments")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.suffix, self.header = path.suffix, header
        self.segment_bytes, self.max_segments = segment_bytes, max_segments
        self.segment_seconds, self.min_free_bytes = segment_seconds, min_free_bytes
        self.session = "poller-" + str(uuid4())
        self.handle = None
        self.sequence = self.records = self.total_bytes = 0
        self.size = 0
        self.next_space_check = 0.0
        self.next_sync = 0.0
        self.closed = False
        self.error = None
        self.report()

    def report(self, error=None):
        if error:
            self.error = error
        status = {
            "session": self.session,
            "segments": self.sequence,
            "records": self.records,
            "written_bytes": self.total_bytes,
            "closed": self.closed,
            "error": self.error,
            "segment_bytes": self.segment_bytes,
            "max_segments": self.max_segments,
        }
        temporary = self.root / ".status.tmp"
        with temporary.open("w") as handle:
            json.dump(status, handle)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.root / "status.json")
        sync_directory(self.root)

    def seal(self):
        if self.handle is None:
            return
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        self.handle = None
        # Readers may retire only files whose complete writes were synced first.
        marker = self.path.with_name(self.path.name + ".sealed")
        temporary = marker.with_name(marker.name + ".tmp")
        with temporary.open("x") as handle:
            handle.write(str(self.size) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(marker)
        sync_directory(self.root)
        self.report()

    def write(self, text):
        if self.closed:
            raise ValueError("Recording is closed")
        encoded = len(text.encode())
        if not text.endswith("\n") or encoded + len(self.header.encode()) > min(
            self.segment_bytes, 65536
        ):
            raise ValueError("Recording requires bounded complete records")
        now = time.monotonic()
        if now >= self.next_space_check:
            self.next_space_check = now + 1
            if shutil.disk_usage(self.root).free < self.min_free_bytes + encoded:
                self.report("free_space")
                raise OSError(errno.ENOSPC, "Recording free-space reserve reached")
        if self.handle and (
            self.size + encoded > self.segment_bytes or now - self.opened_at >= self.segment_seconds
        ):
            self.seal()
        if self.handle is None:
            if len(list(self.root.glob("*" + self.suffix))) >= self.max_segments:
                self.report("raw_quota")
                raise OSError(
                    errno.ENOSPC, "Unread recording quota reached; gateway must drain segments"
                )
            self.sequence += 1
            self.path = self.root / f"{self.sequence:012d}{self.suffix}"
            self.handle = self.path.open("x", encoding="utf-8", newline="")
            self.handle.write(self.header)
            self.size, self.opened_at = len(self.header.encode()), now
        self.handle.write(text)
        self.handle.flush()
        if now >= self.next_sync:
            # Shared-filesystem clients may not see merely buffered writes for tens of seconds.
            os.fsync(self.handle.fileno())
            self.next_sync = now + 1
        self.size += encoded
        self.total_bytes += encoded
        self.records += 1
        return len(text)

    def flush(self):
        if self.handle:
            self.handle.flush()

    def close(self):
        if not self.closed:
            self.seal()
            self.closed = True
            self.report()


def retire_segments(producer, run, *, final=False):
    """Delete sealed raw files only after their complete bytes have a durable cursor."""
    select, delete = RAW_CURSORS[producer.outbox.records]
    for name, offset in producer.connection.execute(select).fetchall():
        path = Path(name)
        if path.parent.parent != run.resolve() or not path.parent.name.endswith(".segments"):
            continue
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Managed recordings must not be symbolic links")
        marker = path.with_name(path.name + ".sealed")
        if marker.is_symlink():
            raise ValueError("Recording seal must not be a symbolic link")
        if path.exists():
            if not marker.exists() and not final:
                continue
            size = path.stat().st_size
            if marker.exists() and int(marker.read_text()) != size:
                raise ValueError("Sealed recording size changed")
            if offset != size:
                continue
            path.unlink()
        marker.unlink(missing_ok=True)
        sync_directory(path.parent)
        with producer.connection:
            producer.connection.execute(delete, (name,))
