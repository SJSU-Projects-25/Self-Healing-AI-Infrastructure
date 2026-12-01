import subprocess
import sys
import time
from pathlib import Path

import pytest

POLLER = Path(__file__).parents[1] / "src/telemetry_poller.py"


@pytest.mark.parametrize("rolling", [False, True])
def test_zero_duration_collects_until_terminated_and_flushes_csv(tmp_path, rolling):
    process = subprocess.Popen(
        [
            sys.executable,
            str(POLLER),
            "--output-dir",
            str(tmp_path),
            "--duration",
            "0",
            "--interval",
            "0.05",
        ]
        + (["--rolling-recordings"] if rolling else []),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 5
        rows = []
        while time.monotonic() < deadline and process.poll() is None:
            files = list(tmp_path.rglob("*.csv"))
            if files:
                rows = files[0].read_text().splitlines()
                if len(rows) >= 3:
                    break
            time.sleep(0.02)
        assert process.poll() is None
        assert len(rows) >= 3
        process.terminate()
        _, error = process.communicate(timeout=3)
        assert process.returncode == 0, error.decode()
        assert "Poller stopped" in error.decode()
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()


@pytest.mark.parametrize(
    "option,value",
    [
        ("--duration", "-1"),
        ("--duration", "nan"),
        ("--duration", "inf"),
        ("--interval", "0"),
        ("--interval", "nan"),
    ],
)
def test_invalid_collection_timing_is_rejected(option, value, tmp_path):
    result = subprocess.run(
        [sys.executable, str(POLLER), "--output-dir", str(tmp_path), option, value],
        capture_output=True,
        timeout=3,
    )
    assert result.returncode == 2
    assert not list(tmp_path.glob("*.csv"))
