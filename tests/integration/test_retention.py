"""Retirement must preserve evidence, receipts and incident processing context."""

from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select, update

from lens.contracts import TelemetryBatch
from lens.inference import VerifiedModel
from lens.storage.incidents import IncidentProcessor
from lens.storage.ingestion import BatchStore, IngestionConflict
from lens.storage.models import (
    BatchRecord,
    EvidenceWindow,
    MetricRollup,
    PredictionRecord,
    Run,
    SampleRecord,
)
from lens.storage.retention import RetentionProcessor
from lens.storage.worker import WorkQueue
from lens.worker import InferenceWorker

from .test_worker import seed

pytestmark = [pytest.mark.postgres, pytest.mark.model]
NOW = 200000.0


def prepare(database, publisher, batch_payload):
    payload = seed(database, publisher, batch_payload)
    InferenceWorker(
        database, VerifiedModel(), queue=WorkQueue(database, settle_seconds=0)
    ).process_once()
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord).values(status="predicted", predicted_state="healthy")
        )
        connection.execute(
            update(BatchRecord).values(received_at=datetime.fromtimestamp(1000, UTC))
        )
    return payload


def drain(database):
    processor = IncidentProcessor(database)
    while processor.process_once():
        pass


def count(database, model):
    with database.connect() as connection:
        return connection.scalar(select(func.count()).select_from(model))


def test_waits_for_incidents_then_summarizes_and_keeps_duplicate_receipt(
    database, publisher, batch_payload
):
    payload = prepare(database, publisher, batch_payload)
    retention = RetentionProcessor(database)
    assert not retention.process_once(now=NOW)
    drain(database)
    assert retention.process_once(now=NOW)
    assert not retention.process_once(now=NOW)
    assert count(database, SampleRecord) == count(database, PredictionRecord) == 0
    with database.connect() as connection:
        row = connection.execute(select(MetricRollup.__table__)).mappings().one()
        assert row["observations"] == 80
        assert row["metrics"]["gpu_util_pct"] == {
            "count": 80,
            "sum": 7200.0,
            "min": 90.0,
            "max": 90.0,
        }
        batch = connection.execute(select(BatchRecord.__table__)).mappings().one()
        assert batch["payload"] == {} and batch["compacted_at"]
        assert connection.scalar(select(Run.compacted_before)) == 300
    store = BatchStore(database)
    publisher = store.authenticate(publisher[0])
    assert store.accept(TelemetryBatch.model_validate(payload), publisher).status == "duplicate"
    payload["batch_sequence"] += 1
    with pytest.raises(IngestionConflict, match="expired"):
        store.accept(TelemetryBatch.model_validate(payload), publisher)


@pytest.mark.parametrize("critical", ["label2", "incident"])
def test_critical_window_preserves_all_raw_evidence(database, publisher, batch_payload, critical):
    prepare(database, publisher, batch_payload)
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.measured_at < 107)
            .values(predicted_state="ib_contention" if critical == "label2" else "allreduce_pause")
        )
    drain(database)
    assert RetentionProcessor(database).process_once(now=NOW)
    assert count(database, SampleRecord) == 80
    assert count(database, PredictionRecord) == 80
    assert count(database, EvidenceWindow) == count(database, MetricRollup) == 1


def test_recent_receipt_pending_inference_and_rollback_block_deletion(
    database, publisher, batch_payload, monkeypatch
):
    prepare(database, publisher, batch_payload)
    drain(database)
    retention = RetentionProcessor(database)
    with database.begin() as connection:
        connection.execute(update(BatchRecord).values(received_at=datetime.fromtimestamp(NOW, UTC)))
    assert not retention.process_once(now=NOW)
    with database.begin() as connection:
        connection.execute(
            update(BatchRecord).values(
                received_at=datetime.fromtimestamp(1000, UTC), processing_status="failed"
            )
        )
    assert not retention.process_once(now=NOW)
    with database.begin() as connection:
        connection.execute(update(BatchRecord).values(processing_status="completed"))
    original = retention._compact

    def crash(*args):
        original(*args)
        raise RuntimeError("controlled crash")

    monkeypatch.setattr(retention, "_compact", crash)
    with pytest.raises(RuntimeError):
        retention.process_once(now=NOW)
    assert count(database, SampleRecord) == 80 and count(database, MetricRollup) == 0
    assert RetentionProcessor(database).process_once(now=NOW)


def test_context_is_protected_across_nodes_and_compactors_serialize(
    database, publisher, batch_payload
):
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy

    payload = prepare(database, publisher, batch_payload)
    later = deepcopy(payload)
    later.update(
        batch_sequence=2,
        window_start=400.0,
        window_end=441.0,
        expected_sources=[{"node_id": "g4", "gpu_index": 0}],
        source_status=[{"node_id": "g4", "gpu_index": 0, "status": "complete"}],
    )
    for row in later["samples"]:
        row.update(
            sample_id=row["sample_id"] + "-later",
            node_id="g4",
            timestamp=row["timestamp"] + 300,
            step_time_observed_at=row["step_time_observed_at"] + 300,
        )
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(later), store.authenticate(publisher[0]))
    InferenceWorker(
        database, VerifiedModel(), queue=WorkQueue(database, settle_seconds=0)
    ).process_once()
    with database.begin() as connection:
        connection.execute(
            update(PredictionRecord).values(status="predicted", predicted_state="healthy")
        )
        connection.execute(
            update(PredictionRecord)
            .where(PredictionRecord.sample_id == "sample-0-later")
            .values(predicted_state="ib_contention")
        )
        connection.execute(
            update(BatchRecord).values(received_at=datetime.fromtimestamp(1000, UTC))
        )
    drain(database)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: RetentionProcessor(database).process_once(now=NOW), range(2)))
    while RetentionProcessor(database).process_once(now=NOW):
        pass
    assert count(database, SampleRecord) == 160
    assert count(database, EvidenceWindow) == 2
    assert count(database, MetricRollup) == 2


def test_training_statistics_survive_raw_retirement(
    database, publisher, batch_payload, progress_payload
):
    from lens.contracts import TrainingProgressBatch
    from lens.storage.models import TrainingStepRecord
    from lens.storage.workspace import history

    prepare(database, publisher, batch_payload)
    progress_payload.update(run_id="example-run", job_id="example-job")
    store = BatchStore(database)
    store.accept(
        TrainingProgressBatch.model_validate(progress_payload), store.authenticate(publisher[0])
    )
    worker = InferenceWorker(database, VerifiedModel(), queue=WorkQueue(database, settle_seconds=0))
    while worker.process_once():
        pass
    with database.begin() as connection:
        connection.execute(
            update(BatchRecord).values(received_at=datetime.fromtimestamp(1000, UTC))
        )
    drain(database)
    before = history(database, "sjsu", start=0, end=300, run_id="example-run")
    assert RetentionProcessor(database).process_once(now=NOW)
    after = history(database, "sjsu", start=0, end=300, run_id="example-run")
    assert (
        sum(p["count"] for p in before["training"])
        == sum(p["count"] for p in after["training"])
        > 0
    )
    assert max(p["max_ms"] for p in before["training"]) == max(
        p["max_ms"] for p in after["training"]
    )
    assert count(database, TrainingStepRecord) == 0
    assert sum(sum(p["statuses"].values()) for p in after["model_points"]) == 80


def test_missing_prediction_or_active_inference_lease_blocks_retirement(
    database, publisher, batch_payload
):
    from sqlalchemy import delete

    prepare(database, publisher, batch_payload)
    drain(database)
    with database.begin() as connection:
        connection.execute(
            update(Run).values(inference_lease_until=datetime.fromtimestamp(9999999999, UTC))
        )
    assert not RetentionProcessor(database).process_once(now=NOW)
    with database.begin() as connection:
        connection.execute(update(Run).values(inference_lease_until=None))
        connection.execute(delete(PredictionRecord).where(PredictionRecord.sample_id == "sample-0"))
    assert not RetentionProcessor(database).process_once(now=NOW)
    assert count(database, SampleRecord) == 80


def test_downgrade_refuses_to_discard_compacted_history(database, publisher, batch_payload):
    from alembic import command

    from .conftest import migration_config

    prepare(database, publisher, batch_payload)
    drain(database)
    assert RetentionProcessor(database).process_once(now=NOW)
    with (
        database.connect() as connection,
        pytest.raises(RuntimeError, match="pre-retention backup"),
    ):
        command.downgrade(migration_config(connection), "0006_incident_lifecycle")
