import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode,status", [("fail", 7), ("wait", 143), ("poller_fail", 9)])
def test_node_wrapper_preserves_exit_status_and_stops_children(tmp_path, mode, status):
    fake = tmp_path / "python3"
    fake.write_text(f"""#!{sys.executable}
import os,signal,sys,time
from pathlib import Path
root=Path(os.environ["LENS_POC_DIR"])
kind="poller" if sys.argv[1].endswith("telemetry_poller.py") else "workload"
signal.signal(signal.SIGTERM,lambda *args: sys.exit(0))
marker=root/(kind+".pid.tmp")
marker.write_text(str(os.getpid()))
marker.replace(root/(kind+".pid"))
if kind=="workload" and os.environ["LENS_TEST_MODE"]=="fail":
    deadline=time.monotonic()+3
    while not (root/"poller.pid").exists() and time.monotonic()<deadline:time.sleep(0.01)
    sys.exit(7)
if kind=="poller" and os.environ["LENS_TEST_MODE"]=="poller_fail":
    deadline=time.monotonic()+3
    while not (root/"workload.pid").exists() and time.monotonic()<deadline:time.sleep(0.01)
    sys.exit(9)
while True:time.sleep(0.05)
""")
    fake.chmod(0o700)
    activate = tmp_path / "activate"
    activate.touch()
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "LENS_ACTIVATE": str(activate),
        "LENS_POC_DIR": str(tmp_path),
        "LENS_TEST_MODE": mode,
    }
    process = subprocess.Popen(
        [
            "bash",
            str(Path(__file__).parents[1] / "src/run_node.sh"),
            str(tmp_path),
            "host",
            "29500",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        if mode == "wait":
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not all(
                (tmp_path / (name + ".pid")).exists() for name in ["poller", "workload"]
            ):
                time.sleep(0.02)
            assert all((tmp_path / (name + ".pid")).exists() for name in ["poller", "workload"])
            process.terminate()
        _, error = process.communicate(timeout=5)
        assert process.returncode == status, error.decode()
        for name in ["poller", "workload"]:
            with pytest.raises(ProcessLookupError):
                os.kill(int((tmp_path / (name + ".pid")).read_text()), 0)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()


@pytest.mark.parametrize("workload_status", [0, 7])
def test_monitored_workload_owns_collector_lifetime(tmp_path, workload_status):
    project = Path(__file__).parents[1]
    root = tmp_path / "deployment"
    (root / "src").mkdir(parents=True)
    (root / "src/telemetry_poller.py").write_text("""import os,signal,time
from pathlib import Path
Path(os.environ["TEST_PID_FILE"]).write_text(str(os.getpid()))
signal.signal(signal.SIGTERM,lambda *args:exit(0))
while True:time.sleep(0.02)
""")
    activate = tmp_path / "activate"
    activate.write_text('export PATH="' + str(Path(sys.executable).parent) + ':$PATH"\n')
    pid_file = tmp_path / "collector.pid"
    env = {
        **os.environ,
        "LENS_ACTIVATE": str(activate),
        "PYTHONPATH": str(project),
        "TEST_PID_FILE": str(pid_file),
    }
    workload = f'import os,time;from pathlib import Path;p=Path(os.environ["TEST_PID_FILE"]);deadline=time.monotonic()+3\nwhile not p.exists() and time.monotonic()<deadline:time.sleep(0.01)\nassert p.exists();time.sleep(0.1);raise SystemExit({workload_status})'
    result = subprocess.run(
        [
            "bash",
            str(project / "scripts/run_monitored_node.sh"),
            str(root),
            str(tmp_path / "output"),
            sys.executable,
            "-c",
            workload,
        ],
        env=env,
        capture_output=True,
        timeout=8,
    )
    assert result.returncode == workload_status, result.stderr.decode()
    node = os.uname().nodename
    assert (tmp_path / "output" / f"exit_code_{node}").read_text().strip() == str(workload_status)
    assert (tmp_path / "output" / f"COMPLETE_{node}").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_one_command_launcher_enables_node_streams_preserves_argv_and_prints_dashboard(tmp_path):
    import json
    import shutil

    project = Path(__file__).parents[1]
    root = tmp_path / "project"
    (root / "scripts").mkdir(parents=True)
    shutil.copyfile(project / "scripts/start_monitoring.sh", root / "scripts/start_monitoring.sh")
    (root / "publisher_token").write_text("x" * 43)
    (root / "demo_endpoint").write_text("https://example.test/api/v1/batches")
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "sbatch").write_text(f"""#!{sys.executable}
import json,os,sys
from pathlib import Path
Path(os.environ["TEST_LAUNCH_CAPTURE"]).write_text(json.dumps(dict(argv=sys.argv[1:],stream=os.environ["LENS_NODE_STREAM"])))
print("424242")
""")
    (tools / "tmux").write_text(f"""#!{sys.executable}
import json,os,sys
from pathlib import Path
Path(os.environ["TEST_LAUNCH_CAPTURE"]+".tmux").write_text(json.dumps(sys.argv[1:]))
""")
    for name in ("sbatch", "tmux"):
        (tools / name).chmod(0o700)
    activate = tmp_path / "activate"
    activate.touch()
    capture = tmp_path / "capture.json"
    env = {
        **os.environ,
        "LENS_ACTIVATE": str(activate),
        "PYTHONPATH": str(project),
        "TEST_LAUNCH_CAPTURE": str(capture),
        "PATH": str(tools)
        + os.pathsep
        + str(Path(sys.executable).parent)
        + os.pathsep
        + os.environ["PATH"],
    }
    result = subprocess.run(
        [
            "bash",
            str(root / "scripts/start_monitoring.sh"),
            "--",
            "python",
            "train.py",
            "a b",
            "literal$()",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(capture.read_text())
    assert json.loads(Path(str(capture) + ".tmux").read_text())[-1] == "1"
    assert "--no-requeue" in payload["argv"]
    assert payload["stream"] == "1" and payload["argv"][-4:] == [
        "python",
        "train.py",
        "a b",
        "literal$()",
    ]
    assert "http://127.0.0.1:3000/" in result.stdout and "gpu-job-424242" in result.stdout
