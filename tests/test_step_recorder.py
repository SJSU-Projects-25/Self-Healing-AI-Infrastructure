import importlib.util
import json
from pathlib import Path

import pytest


def test_recorder_only_emits_after_successful_work_and_completion_sync(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "lens_step_recorder", Path(__file__).parents[1] / "src/training_progress.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock = iter([100.0, 100.1, 100.2, 100.3, 100.4])
    monotonic = iter([1.0, 1.1, 1.2, 1.3, 1.4])
    monkeypatch.setattr(module.time, "time", lambda: next(clock))
    monkeypatch.setattr(module.time, "perf_counter", lambda: next(monotonic))
    calls = []
    recorder = module.ProgressRecorder(
        tmp_path,
        job_id="job",
        session_id="session",
        rank=0,
        world_size=1,
        device_index=0,
        synchronize=lambda: calls.append("sync"),
        timing_method="cpu-wall-v1",
        warmup_steps=1,
    )
    with recorder.step(1, 16):
        assert not recorder.path.read_text()
        calls.append("work")
    with recorder.step(2, 16):
        pass
    with pytest.raises(RuntimeError):
        with recorder.step(3, 16):
            raise RuntimeError("work failed")
    recorder.close()
    events = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert calls[:3] == ["sync", "work", "sync"]
    assert [event["quality"] for event in events] == ["warmup", "valid"]
    assert len({event["event_id"] for event in events}) == 2
    assert events[0]["duration_ms"] == pytest.approx(100.0)
    with pytest.raises(FileExistsError):
        module.ProgressRecorder(
            tmp_path,
            job_id="job",
            session_id="session",
            rank=0,
            world_size=1,
            device_index=0,
            synchronize=lambda: None,
        )
