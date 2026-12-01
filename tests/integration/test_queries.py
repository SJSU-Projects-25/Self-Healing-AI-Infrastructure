import base64
import json
import secrets
import time
from copy import deepcopy

import pytest
from alembic import command
from sqlalchemy import delete, func, insert, select, text

from lens.contracts import TelemetryBatch
from lens.storage.ingestion import BatchStore
from lens.storage.models import BatchRecord, PublisherCredential, Run, SampleRecord

from .conftest import migration_config

pytestmark = pytest.mark.postgres


@pytest.fixture
def reader(database):
    token = secrets.token_urlsafe(32)
    identifier = BatchStore(database).create_publisher(
        "dashboard", "sjsu", token, permission="read"
    )
    return {"Authorization": "Bearer " + token}, identifier


def seed(database, publisher, payload):
    store = BatchStore(database)
    return store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))


def many_samples(payload, count=80):
    payload = deepcopy(payload)
    payload["window_end"] = 200.0
    template = payload["samples"][0]
    payload["samples"] = []
    for index in range(count):
        sample = deepcopy(template)
        sample.update(
            sample_id=f"sample-{index}",
            sample_sequence=index,
            timestamp=100.5 + index,
            step_time_observed_at=100.4 + index,
            gpu_util_pct=float(index),
            ddp_step_time_ms=float(index + 10),
        )
        payload["samples"].append(sample)
    return payload


def test_read_credentials_are_scoped_revocable_and_cannot_publish(
    api, database, publisher, reader, batch_payload
):
    seed(database, publisher, batch_payload)
    auth, identifier = reader
    assert api.get("/api/v1/runs").status_code == 401
    assert (
        api.get("/api/v1/runs", headers={"Authorization": "Bearer " + publisher[0]}).status_code
        == 401
    )
    assert api.post("/api/v1/batches", json=batch_payload, headers=auth).status_code == 401
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("other", "another-cluster", token, permission="read")
    other = {"Authorization": "Bearer " + token}
    assert api.get("/api/v1/runs", headers=other).json()["items"] == []
    assert api.get("/api/v1/runs/example-run", headers=other).status_code == 404
    assert (
        api.get("/api/v1/runs/example-run/series?start=100&end=200", headers=other).status_code
        == 404
    )
    assert api.get("/api/v1/runs", headers=auth).status_code == 200
    BatchStore(database).revoke_publisher(identifier)
    assert api.get("/api/v1/runs", headers=auth).status_code == 401


def test_run_pagination_and_freshness_use_measurement_times(
    api, database, publisher, reader, batch_payload
):
    seed(database, publisher, batch_payload)
    replay = deepcopy(batch_payload)
    replay.update(run_id="recording", mode="replay")
    seed(database, publisher, replay)
    fresh = deepcopy(batch_payload)
    now = time.time()
    fresh.update(run_id="recent", window_start=now - 1, window_end=now + 1)
    fresh["samples"][0].update(timestamp=now, step_time_observed_at=now - 0.1)
    missing = {"node_id": "g9", "gpu_index": 0}
    fresh["expected_sources"].append(missing)
    fresh["source_status"].append({**missing, "status": "missing"})
    seed(database, publisher, fresh)
    auth = reader[0]
    records = []
    cursor = None
    while True:
        params = {"limit": 1}
        if cursor:
            params["cursor"] = cursor
        response = api.get("/api/v1/runs", params=params, headers=auth)
        assert response.status_code == 200
        page = response.json()
        records.extend(page["items"])
        cursor = page["next_cursor"]
        if not cursor:
            break
    assert {r["run_id"] for r in records} == {"example-run", "recording", "recent"}
    assert len(records) == 3
    runs = {r["run_id"]: r for r in records}
    assert runs["example-run"]["data_status"] == "stale"
    assert runs["recording"]["data_status"] == "replay"
    assert runs["recent"]["data_status"] == "missing"
    assert [s["data_status"] for s in runs["recent"]["sources"]] == ["fresh", "missing"]
    assert runs["recent"]["sample_count"] == runs["recent"]["batch_count"] == 1
    assert api.get("/api/v1/runs?cursor=broken", headers=auth).status_code == 422


def test_keyset_snapshot_does_not_skip_or_mix_late_arrivals(
    api, database, publisher, reader, batch_payload
):
    payload = many_samples(batch_payload)
    seed(database, publisher, payload)
    auth = reader[0]
    url = "/api/v1/runs/example-run/telemetry"
    params = {"start": 100, "end": 200, "limit": 7, "node_id": "g8", "gpu_index": 0}
    first = api.get(url, params=params, headers=auth).json()
    late = deepcopy(batch_payload)
    late["batch_sequence"] = 2
    late["samples"][0].update(sample_id="late", sample_sequence=100, timestamp=102.75)
    seed(database, publisher, late)
    items = first["items"]
    cursor = first["next_cursor"]
    while cursor:
        response = api.get(url, params={**params, "cursor": cursor}, headers=auth)
        assert response.status_code == 200
        page = response.json()
        items += page["items"]
        cursor = page["next_cursor"]
    assert len(items) == len({s["sample_id"] for s in items}) == 80
    assert all(s["sample_id"] != "late" for s in items)
    assert items == sorted(items, key=lambda s: (s["timestamp"], s["sample_id"]))
    assert (
        api.get(url, params={**params, "limit": 200}, headers=auth).json()["items"][3]["sample_id"]
        == "late"
    )
    assert (
        api.get(
            url, params={**params, "end": 199, "cursor": first["next_cursor"]}, headers=auth
        ).status_code
        == 422
    )
    assert api.get(url, params={**params, "node_id": "g9"}, headers=auth).json()["items"] == []
    decoded = json.loads(base64.urlsafe_b64decode(first["next_cursor"]))
    for position in ([10**400, "sample-1"], [101.0, "\x00"], [101.0, "\ud800"]):
        decoded["after"] = position
        invalid = base64.urlsafe_b64encode(json.dumps(decoded).encode()).decode()
        assert api.get(url, params={**params, "cursor": invalid}, headers=auth).status_code == 422


def test_series_point_budget_covers_all_selected_sources(
    api, database, publisher, reader, batch_payload
):
    payload = many_samples(batch_payload)
    sources = [{"node_id": node, "gpu_index": gpu} for node in ("g8", "g9") for gpu in (0, 1)]
    payload["expected_sources"] = sources
    payload["source_status"] = [{**source, "status": "complete"} for source in sources]
    for index, sample in enumerate(payload["samples"]):
        sample.update(sources[index % len(sources)])
    seed(database, publisher, payload)
    url = "/api/v1/runs/example-run/series"
    params = {"start": 100, "end": 200, "max_points": 20}
    result = api.get(url, params=params, headers=reader[0]).json()
    assert len(result["points"]) <= 20
    assert sum(point["sample_count"] for point in result["points"]) == 80
    filtered = api.get(
        url, params={**params, "node_id": "g9", "gpu_index": 1}, headers=reader[0]
    ).json()
    assert filtered["stats"]["sample_count"] == 20
    assert all(point["node_id"] == "g9" and point["gpu_index"] == 1 for point in filtered["points"])


def test_series_preserves_spikes_full_window_statistics_and_quality(
    api, database, publisher, reader, batch_payload
):
    payload = many_samples(batch_payload)
    payload["samples"][40]["gpu_util_pct"] = 100.0
    payload["samples"][41]["gpu_util_pct"] = 99.0
    payload["samples"][41]["quality"] = {"gpu_util_pct": "counter_reset"}
    seed(database, publisher, payload)
    response = api.get(
        "/api/v1/runs/example-run/series",
        params={"start": 100, "end": 200, "max_points": 20},
        headers=reader[0],
    )
    assert response.status_code == 200
    series = response.json()
    assert len(series["points"]) <= 20
    assert sum(p["sample_count"] for p in series["points"]) == 80
    assert max(p["metrics"]["gpu_util_pct"]["max"] for p in series["points"]) == 100.0
    stats = series["stats"]
    assert stats["sample_count"] == 80
    assert stats["flagged_sample_count"] == 1
    assert stats["metrics"]["gpu_util_pct"]["count"] == 79
    assert stats["metrics"]["gpu_util_pct"]["mean"] == pytest.approx(
        (sum(range(80)) - 40 - 41 + 100) / 79
    )
    assert stats["step_p95_ms"] == pytest.approx(85.05)
    empty = api.get("/api/v1/runs/example-run/series?start=500&end=600", headers=reader[0]).json()
    assert empty["points"] == []
    assert empty["stats"]["step_p95_ms"] is None
    assert empty["stats"]["sample_count"] == 0


@pytest.mark.parametrize(
    "query",
    [
        "start=0&end=90000",
        "start=200&end=100",
        "start=100&end=100",
        "start=nan&end=200",
        "start=100&end=inf",
        "start=100&end=200&limit=2001",
        "start=100&end=200&node_id=%00",
    ],
)
def test_query_limits_reject_invalid_windows_and_filters(
    api, database, publisher, reader, batch_payload, query
):
    seed(database, publisher, batch_payload)
    assert (
        api.get("/api/v1/runs/example-run/telemetry?" + query, headers=reader[0]).status_code == 422
    )


def test_projection_deduplicates_samples_and_rolls_back_conflicts(
    api, database, publisher, reader, batch_payload
):
    seed(database, publisher, batch_payload)
    duplicate = deepcopy(batch_payload)
    duplicate["batch_sequence"] = 2
    seed(database, publisher, duplicate)
    detail = api.get("/api/v1/runs/example-run", headers=reader[0]).json()["run"]
    assert detail["sample_count"] == 1 and detail["batch_count"] == 2
    for change in ({"gpu_util_pct": 12.0}, {"sample_id": "renamed"}):
        conflicting = deepcopy(batch_payload)
        conflicting["batch_sequence"] = 3
        conflicting["samples"][0].update(change)
        result = api.post(
            "/api/v1/batches", headers={"Authorization": "Bearer " + publisher[0]}, json=conflicting
        )
        assert result.status_code == 409
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(SampleRecord)) == 1
        assert connection.scalar(select(func.count()).select_from(BatchRecord)) == 2


def test_migration_backfills_existing_batches_and_preserves_privileges(
    database, publisher, batch_payload
):
    seed(database, publisher, many_samples(batch_payload, 30))
    token = secrets.token_urlsafe(32)
    reader_id = BatchStore(database).create_publisher("reader", "sjsu", token, permission="read")
    with database.begin() as connection:
        config = migration_config(connection)
        command.downgrade(config, "0001_ingestion")
        assert connection.scalar(text("SELECT count(*) FROM batches")) == 1
        command.upgrade(config, "head")
        assert connection.scalar(select(func.count()).select_from(SampleRecord)) == 30
        row = connection.execute(select(Run.__table__)).mappings().one()
        assert row["sample_count"] == 30
        assert row["source_progress"][0]["sample_count"] == 30
        assert (
            connection.scalar(
                select(PublisherCredential.revoked_at).where(PublisherCredential.id == reader_id)
            )
            is not None
        )
    assert BatchStore(database).authenticate(publisher[0]) is not None
    assert BatchStore(database).authenticate(token) is None


def test_conflicting_historical_samples_abort_backfill_without_losing_batches(
    database, publisher, batch_payload
):
    seed(database, publisher, batch_payload)
    with database.begin() as connection:
        command.downgrade(migration_config(connection), "0001_ingestion")
        # Read only columns that exist at the historical revision under test.
        row = (
            connection.execute(
                select(
                    BatchRecord.run_pk,
                    BatchRecord.publisher_id,
                    BatchRecord.producer_id,
                    BatchRecord.producer_session_id,
                    BatchRecord.payload,
                )
            )
            .mappings()
            .one()
        )
        changed = deepcopy(row["payload"])
        changed["samples"][0]["gpu_util_pct"] = 5.0
        bad_id = connection.scalar(
            insert(BatchRecord)
            .values(
                run_pk=row["run_pk"],
                publisher_id=row["publisher_id"],
                producer_id=row["producer_id"],
                producer_session_id=row["producer_session_id"],
                batch_sequence=2,
                payload_hash="a" * 64,
                payload=changed,
            )
            .returning(BatchRecord.id)
        )
    try:
        with pytest.raises(RuntimeError, match="Conflicting existing sample identities"):
            with database.begin() as connection:
                command.upgrade(migration_config(connection), "head")
        with database.connect() as connection:
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0001_ingestion"
            )
            assert connection.scalar(select(func.count()).select_from(BatchRecord)) == 2
    finally:
        with database.begin() as connection:
            connection.execute(delete(BatchRecord).where(BatchRecord.id == bad_id))
            command.upgrade(migration_config(connection), "head")
