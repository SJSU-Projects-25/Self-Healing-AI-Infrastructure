"""Run a job child with bounded stdout/stderr and forward termination to its group."""

import argparse
import codecs
import logging
import os
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path


class CheckedLog(RotatingFileHandler):
    def shouldRollover(self, record):
        message = self.format(record) + self.terminator
        self.stream.seek(0, os.SEEK_END)
        return self.stream.tell() + len(message.encode("utf-8")) > self.maxBytes

    def handleError(self, record):
        raise OSError("Cannot retain child log") from sys.exc_info()[1]


def run(path, command, *, max_bytes=1024 * 1024, min_free_bytes=64 * 1024 * 1024, resume=False):
    if max_bytes < 64 or min_free_bytes < 0:
        raise ValueError("Invalid child log budget")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for candidate in (path, Path(str(path) + ".1"), Path(str(path) + ".2")):
        if candidate.is_symlink():
            raise ValueError("Child log cannot be a symbolic link")
        if candidate.exists():
            info = candidate.stat()
            if not resume:
                raise ValueError("Child log already exists; use a new run directory")
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_size > max_bytes
            ):
                raise ValueError("Resumed log must be a bounded regular file owned by this user")
    handler = CheckedLog(path, maxBytes=max_bytes, backupCount=2, encoding="utf-8")
    handler.terminator = ""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    child = None
    previous = {}
    stop_deadline = None

    def forward(signum, frame):
        nonlocal stop_deadline
        if stop_deadline is None:
            stop_deadline = time.monotonic() + 10
        if child is not None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, forward)
        if shutil.disk_usage(path.parent).free < min_free_bytes:
            raise OSError("Child log free-space reserve reached")
        child = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
        )
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            next_check = 0
            while True:
                if stop_deadline is not None and time.monotonic() >= stop_deadline:
                    forward(signal.SIGKILL, None)
                if time.monotonic() >= next_check:
                    next_check = time.monotonic() + 1
                    if shutil.disk_usage(path.parent).free < min_free_bytes:
                        raise OSError("Child log free-space reserve reached")
                if not selector.select(timeout=1):
                    continue
                block = os.read(child.stdout.fileno(), min(4096, max_bytes // 4))
                text = decoder.decode(block, final=not block)
                handler.emit(logging.makeLogRecord({"msg": text}))
                if not block:
                    break
        result = child.wait()
        return result if result >= 0 else 128 - result
    finally:
        if child is not None:
            # Descendants may outlive the immediate child; release the whole owned group.
            forward(signal.SIGTERM, None)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                forward(signal.SIGKILL, None)
                child.wait()
            forward(signal.SIGKILL, None)
            child.stdout.close()
        handler.close()
        for signum, prior in previous.items():
            signal.signal(signum, prior)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the same owned bounded log after a gateway restart",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply the child command after --")
    try:
        return run(args.path, command, resume=args.resume)
    except (OSError, ValueError) as error:
        print(f"Bounded child stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
