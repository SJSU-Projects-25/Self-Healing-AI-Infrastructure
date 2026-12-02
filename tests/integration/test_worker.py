import secrets
from copy import deepcopy
from datetime import timedelta

import pytest
from alembic import command
from sqlalchemy import func, select, update

from lens.contracts import TelemetryBatch, TrainingProgressBatch
from lens.inference import VerifiedModel
from lens.storage.ingestion import BatchStore
from lens.storage.models import BatchRecord, PredictionRecord, Run
from lens.storage.worker import LostLease, WorkQueue
from lens.worker import InferenceWorker

from .conftest import migration_config

pytestmark = [pytest.mark.postgres, pytest.mark.model]


@pytest.fixture(scope="module")
def model():
    return VerifiedModel()


def seed(
    database, publisher, batch_payload, *, count=80, run_id="example-run", missing_steps=False
):
    payload = deepcopy(batch_payload)
    payload.update(run_id=run_id, window_end=141.0)
    template = payload["samples"][0]
    payload["samples"] = []
    for index in range(count):
        timestamp = 100.5 + index * 0.5
        row = {
            **deepcopy(template),
            "sample_id": f"sample-{index}",
            "timestamp": timestamp,
            "sample_sequence": index,
            "step_time_observed_at": timestamp - 0.1,
        }
        if missing_steps:
            row.update(ddp_step_time_ms=None, step_time_observed_at=None)
            row["quality"]["ddp_step_time_ms"] = "not_collected"
        payload["samples"].append(row)
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    return payload


def test_worker_persists_actual_model_predictions_and_scoped_api(
    api, database, publisher, batch_payload, model
):
    payload = seed(database, publisher, batch_payload)
    queue = WorkQueue(database, settle_seconds=0)
    worker = InferenceWorker(database, model, queue=queue)
    assert worker.process_once() and not worker.process_once()
    with database.connect() as connection:
        rows = (
            connection.execute(
                select(PredictionRecord.__table__).order_by(PredictionRecord.measured_at)
            )
            .mappings()
            .all()
        )
        assert len(rows) == 80
        assert sum(r["status"] == "predicted" for r in rows) == 20
        assert all(r["probabilities"] is None for r in rows[:60])
        assert all(abs(sum(r["probabilities"].values()) - 1) < 1e-6 for r in rows[60:])
        assert {r["model_version"] for r in rows} == {model.model_version}
    # Repeated samples under another accepted batch do not create another prediction.
    payload["batch_sequence"] = 2
    BatchStore(database).accept(
        TelemetryBatch.model_validate(payload), BatchStore(database).authenticate(publisher[0])
    )
    assert worker.process_once()
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("prediction reader", "sjsu", token, permission="read")
    headers = {"Authorization": "Bearer " + token}
    path = "/api/v1/runs/example-run/predictions"
    query = {"start": 100.0, "end": 141.0, "limit": 7}
    response = api.get(path, params=query, headers=headers)
    assert response.status_code == 200, response.text
    first = response.json()
    assert first["model"]["stage"] == "experimental" and not first["model"]["alerts_enabled"]
    assert first["summary"]["processed_count"] == 80
    assert first["summary"]["statuses"] == {"predicted": 20, "warming_up": 60}
    assert first["queue"]["completed"] == 2
    ids = [r["sample_id"] for r in first["items"]]
    cursor = first["next_cursor"]
    while cursor:
        page = api.get(path, params={**query, "cursor": cursor}, headers=headers).json()
        ids.extend(r["sample_id"] for r in page["items"])
        cursor = page["next_cursor"]
    assert len(ids) == len(set(ids)) == 80
    assert (
        api.get(path, params={**query, "node_id": "other"}, headers=headers).json()["items"] == []
    )
    assert (
        api.get(path, params=query, headers={"Authorization": "Bearer " + publisher[0]}).status_code
        == 401
    )
    other = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("other", "other", other, permission="read")
    assert (
        api.get(path, params=query, headers={"Authorization": "Bearer " + other}).status_code == 404
    )


def test_run_claims_serialize_and_expired_worker_cannot_commit(
    database, publisher, batch_payload, model
):
    payload = seed(database, publisher, batch_payload)
    payload["batch_sequence"] = 2
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    seed(database, publisher, batch_payload, run_id="other-run")
    queue = WorkQueue(database, settle_seconds=0)
    queue.register(model)
    first, second = queue.claim(), queue.claim()
    assert first.run_pk != second.run_pk
    assert queue.claim() is None
    with database.begin() as connection:
        connection.execute(
            update(Run)
            .where(Run.id == first.run_pk)
            .values(inference_lease_until=func.now() - timedelta(seconds=1))
        )
    replacement = queue.claim()
    assert replacement.run_pk == first.run_pk and replacement.token != first.token
    with pytest.raises(LostLease):
        queue.finish(first, [], model)
    queue.finish(replacement, [], model)
    queue.finish(second, [], model)
    last = queue.claim()
    assert last is not None and last.run_pk == first.run_pk
    queue.finish(last, [], model)
    assert queue.claim() is None


def test_worker_errors_have_bounded_retries_without_partial_predictions(
    database, publisher, batch_payload, model, monkeypatch
):
    seed(database, publisher, batch_payload)
    queue = WorkQueue(database, settle_seconds=0, max_attempts=2)
    worker = InferenceWorker(database, model, queue=queue)
    monkeypatch.setattr(
        worker, "_stream", lambda *args: (_ for _ in ()).throw(RuntimeError("controlled failure"))
    )
    assert worker.process_once()
    assert not worker.process_once()
    with database.begin() as connection:
        connection.execute(
            update(BatchRecord).values(next_attempt_at=func.now() - timedelta(seconds=1))
        )
    assert worker.process_once() and not worker.process_once()
    with database.connect() as connection:
        batch = connection.execute(select(BatchRecord.__table__)).mappings().one()
        assert batch["processing_status"] == "failed" and batch["processing_attempts"] == 2
        assert batch["processing_error"] == "inference_error"
        assert connection.scalar(select(func.count()).select_from(PredictionRecord)) == 0


def test_live_completed_steps_are_joined_backward_and_missing_inputs_remain_unknown(
    database, publisher, batch_payload, progress_payload, model
):
    seed(database, publisher, batch_payload, missing_steps=True)
    queue = WorkQueue(database, settle_seconds=0)
    worker = InferenceWorker(database, model, queue=queue)
    progress_payload.update(expected_ranks=[{"rank": 0, "node_id": "g8"}], window_end=141.0)
    template = progress_payload["events"][0]
    progress_payload["events"] = []
    for index in range(80):
        completed = 100.4 + index * 0.5
        progress_payload["events"].append(
            {
                **template,
                "event_id": f"step-{index}",
                "step_sequence": index + 1,
                "completed_at": completed,
                "started_at": completed - 0.02,
                "duration_ms": 20.0,
                "quality": "warmup" if index < 5 else "valid",
            }
        )
    store = BatchStore(database)
    store.accept(
        TrainingProgressBatch.model_validate(progress_payload), store.authenticate(publisher[0])
    )
    with database.begin() as connection:
        connection.execute(
            update(BatchRecord).values(received_at=func.now() - timedelta(seconds=16))
        )
    while worker.process_once():
        pass
    with database.connect() as connection:
        rows = (
            connection.execute(
                select(PredictionRecord.__table__).order_by(PredictionRecord.measured_at)
            )
            .mappings()
            .all()
        )
    assert len(rows) == 80
    predicted = [r for r in rows if r["status"] == "predicted"]
    assert predicted and all(r["step_source"] == "completed_step" for r in predicted)
    assert all(r["step_observed_at"] <= r["measured_at"] for r in predicted)
    assert rows[0]["status"] == "unavailable" and rows[0]["predicted_state"] is None


def test_late_samples_do_not_rewrite_predictions_or_change_a_read_snapshot(
    api, database, publisher, batch_payload, model
):
    payload = seed(database, publisher, batch_payload)
    worker = InferenceWorker(database, model, queue=WorkQueue(database, settle_seconds=0))
    worker.process_once()
    token = secrets.token_urlsafe(32)
    store = BatchStore(database)
    store.create_publisher("snapshot reader", "sjsu", token, permission="read")
    headers = {"Authorization": "Bearer " + token}
    path = "/api/v1/runs/example-run/predictions"
    query = {"start": 100, "end": 141, "limit": 5}
    first = api.get(path, params=query, headers=headers).json()
    payload["batch_sequence"] = 2
    late = deepcopy(payload["samples"][0])
    late.update(
        sample_id="late", timestamp=130.25, sample_sequence=999, step_time_observed_at=130.15
    )
    payload["samples"] = [late]
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    assert worker.process_once()
    current = api.get(path, params=query, headers=headers).json()
    assert current["summary"]["statuses"]["late_data"] == 1
    previous = api.get(
        path, params={**query, "cursor": first["next_cursor"]}, headers=headers
    ).json()
    assert previous["summary"]["processed_count"] == 80
    assert "late_data" not in previous["summary"]["statuses"]
    with database.connect() as connection:
        row = (
            connection.execute(
                select(PredictionRecord.__table__).where(PredictionRecord.sample_id == "late")
            )
            .mappings()
            .one()
        )
        assert row["predicted_state"] is None and row["probabilities"] is None


def test_reply_loss_after_prediction_commit_cannot_requeue_or_duplicate_work(
    database, publisher, batch_payload, model, monkeypatch
):
    seed(database, publisher, batch_payload)
    queue = WorkQueue(database, settle_seconds=0)
    worker = InferenceWorker(database, model, queue=queue)
    finish = queue.finish

    def lost_reply(*args):
        finish(*args)
        raise RuntimeError("connection lost after durable finish")

    monkeypatch.setattr(queue, "finish", lost_reply)
    assert worker.process_once() and not worker.process_once()
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(PredictionRecord)) == 80
        assert connection.scalar(select(BatchRecord.processing_status)) == "completed"


def test_inference_projection_can_be_rebuilt_after_schema_rollback(
    database, publisher, batch_payload, model
):
    seed(database, publisher, batch_payload)
    worker = InferenceWorker(database, model, queue=WorkQueue(database, settle_seconds=0))
    assert worker.process_once()
    with database.begin() as connection:
        digest = connection.scalar(select(BatchRecord.payload_hash))
        before = connection.execute(
            select(
                PredictionRecord.sample_id,
                PredictionRecord.status,
                PredictionRecord.predicted_state,
            ).order_by(PredictionRecord.sample_id)
        ).all()
        command.downgrade(migration_config(connection), "0004_training_progress")
        command.upgrade(migration_config(connection), "head")
        assert connection.scalar(select(BatchRecord.payload_hash)) == digest
        assert connection.scalar(select(BatchRecord.processing_status)) == "pending"
    restarted = InferenceWorker(database, model, queue=WorkQueue(database, settle_seconds=0))
    assert restarted.process_once()
    with database.connect() as connection:
        after = connection.execute(
            select(
                PredictionRecord.sample_id,
                PredictionRecord.status,
                PredictionRecord.predicted_state,
            ).order_by(PredictionRecord.sample_id)
        ).all()
    assert after == before


def test_gpu_read_failure_reaches_model_as_unavailable_not_healthy(
    database, publisher, batch_payload, model
):
    from lens.collection import convert_row

    payload = seed(database, publisher, batch_payload)
    worker = InferenceWorker(database, model, queue=WorkQueue(database, settle_seconds=0))
    assert worker.process_once()
    missing = convert_row(
        dict(
            timestamp="141.1",
            node_id="g8",
            job_id="example-job",
            gpu_index="-1",
            gpu_util_pct="",
            gpu_mem_used_mb="",
            collector_session_id=payload["samples"][0]["collector_session_id"],
            sample_sequence="80",
        ),
        session="unused",
        sequence=80,
        job_id="example-job",
        expected_gpu_index=0,
    )
    payload.update(batch_sequence=2, window_start=141.0, window_end=142.0, samples=[missing])
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    assert worker.process_once()
    with database.connect() as c:
        result = (
            c.execute(
                select(PredictionRecord.__table__).where(
                    PredictionRecord.sample_id == missing["sample_id"]
                )
            )
            .mappings()
            .one()
        )
    assert result["status"] == "unavailable" and result["predicted_state"] is None
    assert result["probabilities"] is None


def test_late_step_stream_waits_without_spending_failure_retries(
    database, publisher, batch_payload, progress_payload, model
):
    seed(database, publisher, batch_payload, missing_steps=True)
    template = progress_payload["events"][0]
    with database.begin() as c:
        c.execute(
            update(Run).values(
                training_sources=[
                    dict(
                        rank=0,
                        node_id="g8",
                        training_session_id=progress_payload["training_session_id"],
                    )
                ]
            )
        )
    queue = WorkQueue(database, settle_seconds=0)
    worker = InferenceWorker(database, model, queue=queue)
    assert worker.process_once()
    with database.begin() as c:
        row = c.execute(select(BatchRecord.__table__)).mappings().one()
        assert row["processing_status"] == "pending" and row["processing_attempts"] == 0
        assert c.scalar(select(func.count()).select_from(PredictionRecord)) == 0
        c.execute(update(BatchRecord).values(next_attempt_at=func.now() - timedelta(seconds=1)))
    progress_payload.update(expected_ranks=[dict(rank=0, node_id="g8")], window_end=141.0)
    progress_payload["events"] = [
        {
            **template,
            "event_id": f"late-step-{index}",
            "step_sequence": index + 1,
            "completed_at": 100.4 + index * 0.5,
            "started_at": 100.38 + index * 0.5,
            "duration_ms": 20.0,
            "quality": "valid",
        }
        for index in range(80)
    ]
    store = BatchStore(database)
    store.accept(
        TrainingProgressBatch.model_validate(progress_payload), store.authenticate(publisher[0])
    )
    assert worker.process_once()
    with database.connect() as c:
        assert (
            c.scalar(
                select(func.count())
                .select_from(PredictionRecord)
                .where(PredictionRecord.status == "predicted")
            )
            == 20
        )


def test_step_wait_expires_and_other_runs_continue(database, publisher, batch_payload, model):
    seed(database, publisher, batch_payload, missing_steps=True)
    seed(database, publisher, batch_payload, run_id="other-run")
    with database.begin() as c:
        c.execute(
            update(Run)
            .where(Run.run_id == "example-run")
            .values(training_sources=[dict(rank=0, node_id="g8", training_session_id="missing")])
        )
    worker = InferenceWorker(database, model, queue=WorkQueue(database, settle_seconds=0))
    assert worker.process_once()  # defer missing steps
    assert worker.process_once()  # another run is not blocked
    with database.begin() as c:
        c.execute(
            update(BatchRecord).values(
                received_at=func.now() - timedelta(seconds=16),
                next_attempt_at=func.now() - timedelta(seconds=1),
            )
        )
    assert worker.process_once()
    with database.connect() as c:
        assert (
            c.scalar(
                select(func.count())
                .select_from(PredictionRecord)
                .where(PredictionRecord.status == "unavailable")
            )
            == 80
        )


def test_default_queue_accepts_settled_work_without_three_second_delay(
    database, publisher, batch_payload, model
):
    payload = seed(database, publisher, batch_payload)
    worker = InferenceWorker(database, model)
    with database.begin() as c:
        c.execute(update(BatchRecord).values(received_at=func.now() - timedelta(seconds=1.5)))
    assert worker.process_once()
    payload["batch_sequence"] = 2
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    with database.begin() as c:
        c.execute(
            update(BatchRecord)
            .where(BatchRecord.batch_sequence == 2)
            .values(received_at=func.now() + timedelta(seconds=1))
        )
    assert not worker.process_once()
