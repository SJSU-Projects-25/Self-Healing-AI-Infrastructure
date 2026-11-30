from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import event, func, inspect, select, text
from sqlalchemy.exc import OperationalError

from lens.admin import main as admin_main
from lens.api.app import create_app
from lens.contracts import BatchReceipt, TelemetryBatch
from lens.settings import Settings
from lens.storage.database import SCHEMA_REVISION
from lens.storage.ingestion import BatchStore, token_hash
from lens.storage.models import BatchRecord, PublisherCredential, Run

from .conftest import migration_config

pytestmark = pytest.mark.postgres


def headers(publisher):
    return {"Authorization": "Bearer " + publisher[0]}


def count(database, model):
    with database.connect() as connection:
        return connection.scalar(select(func.count()).select_from(model))


def test_persists_payload_and_pending_work_before_returning_receipt(
    api, database, publisher, batch_payload
):
    response = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    assert response.status_code == 202
    receipt = BatchReceipt.model_validate(response.json())
    assert receipt.matches(TelemetryBatch.model_validate(batch_payload))
    with database.connect() as connection:
        row = connection.execute(select(BatchRecord.__table__)).mappings().one()
        assert row["processing_status"] == "pending"
        assert row["payload"]["samples"][0]["gpu_util_pct"] == 90.0
        assert row["publisher_id"] == publisher[1]
        assert row["received_at"].timestamp() == receipt.received_at
    assert count(database, Run) == 1


def test_retry_returns_original_receipt_without_a_second_pending_batch(
    api, database, publisher, batch_payload
):
    first = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher)).json()
    batch_payload["created_at"] += 100
    response = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    assert response.status_code == 200
    assert response.json() == {**first, "status": "duplicate"}
    assert count(database, BatchRecord) == 1


def test_conflicting_content_is_rejected_without_overwriting(
    api, database, publisher, batch_payload
):
    api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    batch_payload["samples"][0]["gpu_util_pct"] = 1.0
    response = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    assert response.status_code == 409
    with database.connect() as connection:
        assert connection.scalar(select(BatchRecord.payload))["samples"][0]["gpu_util_pct"] == 90.0


@pytest.mark.parametrize(("field", "value"), [("job_id", "different-job"), ("mode", "replay")])
def test_run_metadata_conflict_rolls_back_new_batch(
    api, database, publisher, batch_payload, field, value
):
    api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    batch_payload.update(batch_sequence=2, **{field: value})
    assert (
        api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher)).status_code
        == 409
    )
    assert count(database, BatchRecord) == 1


def test_concurrent_identical_posts_create_one_batch(api, database, publisher, batch_payload):
    def submit(_):
        return api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(submit, range(4)))
    assert sorted(response.status_code for response in responses) == [200, 200, 200, 202]
    assert len({response.json()["received_at"] for response in responses}) == 1
    assert count(database, BatchRecord) == count(database, Run) == 1


def test_cluster_scopes_revocation_and_hashed_tokens(api, database, publisher, batch_payload):
    assert (
        api.post(
            "/api/v1/batches", json=batch_payload, headers={"Authorization": "Bearer " + "z" * 43}
        ).status_code
        == 401
    )
    wrong_scope = deepcopy(batch_payload)
    wrong_scope["cluster_id"] = "another-cluster"
    assert (
        api.post("/api/v1/batches", json=wrong_scope, headers=headers(publisher)).status_code == 403
    )
    assert count(database, Run) == 0
    with database.connect() as connection:
        assert connection.scalar(select(PublisherCredential.token_hash)) == token_hash(publisher[0])
    assert BatchStore(database).revoke_publisher(publisher[1])
    assert (
        api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher)).status_code
        == 401
    )


def test_failed_commit_does_not_acknowledge_or_leave_partial_rows(
    api, database, publisher, batch_payload
):
    engine = api.app.state.store.engine

    def fail_commit(connection):
        raise OperationalError("commit", {}, RuntimeError("simulated lost database connection"))

    event.listen(engine, "commit", fail_commit)
    try:
        response = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    finally:
        event.remove(engine, "commit", fail_commit)
    assert response.status_code == 503
    assert count(database, BatchRecord) == count(database, Run) == 0
    assert (
        api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher)).status_code
        == 202
    )


def test_retry_after_api_restart_is_still_a_duplicate(api, database_url, publisher, batch_payload):
    first = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher)).json()
    with TestClient(create_app(Settings(database_url))) as restarted:
        response = restarted.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    assert response.status_code == 200
    assert response.json() == {**first, "status": "duplicate"}


def test_large_sequence_does_not_overflow_postgresql_integer(api, publisher, batch_payload):
    batch_payload["batch_sequence"] = 2**40
    response = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    assert response.status_code == 202
    assert response.json()["batch_sequence"] == 2**40


def test_invalid_payload_has_no_database_side_effects(api, database, publisher, batch_payload):
    batch_payload["samples"][0]["gpu_util_pct"] = "private-invalid-value"
    response = api.post("/api/v1/batches", json=batch_payload, headers=headers(publisher))
    assert response.status_code == 422
    assert "private-invalid-value" not in response.text
    assert count(database, Run) == count(database, BatchRecord) == 0


def test_admin_provisions_and_revokes_without_printing_tokens(
    database, database_url, monkeypatch, tmp_path, capsys
):
    import json

    monkeypatch.setenv("LENS_DATABASE_URL", database_url)
    monkeypatch.delenv("LENS_DATABASE_URL_FILE", raising=False)
    path = tmp_path / "publisher_token"
    assert (
        admin_main(
            [
                "create-publisher",
                "--name",
                "test CLI",
                "--cluster-id",
                "sjsu",
                "--token-file",
                str(path),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    token = path.read_text().strip()
    assert token not in output
    assert BatchStore(database).authenticate(token) is not None
    credential_id = json.loads(output)["credential_id"]
    assert admin_main(["revoke-publisher", "--credential-id", credential_id]) == 0
    assert BatchStore(database).authenticate(token) is None


def test_readiness_detects_schema_mismatch(api, database):
    assert api.get("/health/ready").status_code == 200
    with database.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num='outdated'"))
    try:
        assert api.get("/health/ready").status_code == 503
    finally:
        with database.begin() as connection:
            connection.execute(
                text("UPDATE alembic_version SET version_num=:version"),
                {"version": SCHEMA_REVISION},
            )


def test_migrations_upgrade_downgrade_and_match_models(database):
    with database.begin() as connection:
        config = migration_config(connection)
        command.downgrade(config, "base")
        assert inspect(connection).get_table_names() == ["alembic_version"]
        command.upgrade(config, "head")
        command.check(config)
