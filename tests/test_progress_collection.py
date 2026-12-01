import json

import pytest

from lens.contracts import parse_batch
from lens.progress_collection import ProgressProducer


def test_progress_journal_waits_for_newline_and_recovers_outbox(
    tmp_path, progress_payload, monkeypatch
):
    import lens.progress_collection as module

    config = {
        key: progress_payload[key]
        for key in (
            "cluster_id",
            "run_id",
            "job_id",
            "training_session_id",
            "expected_ranks",
            "mode",
        )
    }
    row = {
        **progress_payload["events"][0],
        "job_id": config["job_id"],
        "training_session_id": config["training_session_id"],
        "world_size": 2,
    }
    source = tmp_path / "steps_rank0.jsonl"
    body = json.dumps(row)
    source.write_text(body[:-1])
    first = ProgressProducer(tmp_path / "state.db", tmp_path / "out", **config)
    assert first.read_file(source) == 0
    with pytest.raises(ValueError, match="incomplete record"):
        first.read_file(source, final=True)
    with source.open("a") as handle:
        handle.write(body[-1:] + "\n")
    assert first.read_file(source) == 1
    with monkeypatch.context() as scoped:
        scoped.setattr(module, "write_batch", lambda *args: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            first.produce(now=110.0, final=True)
    first.close()
    second = ProgressProducer(tmp_path / "state.db", tmp_path / "out", **config)
    assert second.read_file(source) == 0
    assert second.produce(now=110.0, final=True) == 0
    batch = parse_batch(next((tmp_path / "out").glob("batch_*.json")).read_bytes())
    assert batch.final and len(batch.events) == 1
    source.write_text("{}\n")
    with pytest.raises(ValueError, match="truncated"):
        second.read_file(source)
    second.close()
