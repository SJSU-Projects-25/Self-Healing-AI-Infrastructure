import os
import signal
import subprocess
import sys
import time

import pytest

from lens import bounded_log


def test_child_logs_rotate_with_byte_bounds_and_preserve_failure(tmp_path):
    path = tmp_path / "training.log"
    result = bounded_log.run(
        path,
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('🙂'*20000); sys.stderr.write('last error'); sys.exit(7)",
        ],
        max_bytes=8192,
    )
    assert result == 7
    logs = list(tmp_path.glob("training.log*"))
    assert len(logs) == 3 and all(p.stat().st_size <= 8192 for p in logs)
    assert "last error" in path.read_text()
    with pytest.raises(ValueError, match="already exists"):
        bounded_log.run(path, [sys.executable, "-c", "pass"])


def test_log_preserves_lines_and_split_utf8_characters(tmp_path):
    path = tmp_path / "child.log"
    text = "Maximum resident set size: 21620\n🙂done\n"
    code = f"import os,time; data={text.encode()!r}; [(os.write(1,bytes([byte])),time.sleep(0.001)) for byte in data]"
    assert bounded_log.run(path, [sys.executable, "-c", code]) == 0
    assert path.read_text() == text


def test_log_failure_stops_child_and_does_not_report_success(tmp_path, monkeypatch):
    monkeypatch.setattr(
        bounded_log.CheckedLog, "emit", lambda *args: (_ for _ in ()).throw(OSError("disk full"))
    )
    marker = tmp_path / "child.pid"
    command = [
        sys.executable,
        "-u",
        "-c",
        f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); print('started'); time.sleep(30)",
    ]
    with pytest.raises(OSError, match="disk full"):
        bounded_log.run(tmp_path / "child.log", command)
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_termination_reaches_logged_child(tmp_path):
    marker = tmp_path / "child.pid"
    child = f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lens.bounded_log",
            "--path",
            str(tmp_path / "child.log"),
            "--",
            sys.executable,
            "-c",
            child,
        ],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        process.terminate()
        assert process.wait(timeout=5) == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def test_gateway_resume_appends_and_keeps_rotation_bounded(tmp_path):
    path = tmp_path / "gateway.log"
    assert (
        bounded_log.run(path, [sys.executable, "-c", "print('before restart')"], max_bytes=1024)
        == 0
    )
    assert (
        bounded_log.run(
            path, [sys.executable, "-c", "print('after restart')"], max_bytes=1024, resume=True
        )
        == 0
    )
    assert path.read_text() == "before restart\nafter restart\n"
    assert (
        bounded_log.run(
            path,
            [sys.executable, "-c", "print('x'*10000);print('final')"],
            max_bytes=1024,
            resume=True,
        )
        == 0
    )
    logs = list(tmp_path.glob("gateway.log*"))
    assert len(logs) == 3 and all(p.stat().st_size <= 1024 for p in logs)
    assert path.read_text().endswith("final\n")


def test_resume_rejects_symlink_and_oversized_logs(tmp_path):
    path = tmp_path / "gateway.log"
    target = tmp_path / "archive"
    target.write_text("preserve original")
    path.symlink_to(target)
    with pytest.raises(ValueError, match="symbolic link"):
        bounded_log.run(path, [sys.executable, "-c", "pass"], resume=True)
    assert target.read_text() == "preserve original"
    path.unlink()
    path.write_text("x" * 1025)
    with pytest.raises(ValueError, match="bounded regular file"):
        bounded_log.run(path, [sys.executable, "-c", "pass"], max_bytes=1024, resume=True)
