import secrets
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import func, select

from lens.storage import scheduler
from lens.storage.ingestion import BatchStore
from lens.storage.models import PredictionRecord, Run, SchedulerBucket
from tests.test_scheduler import snapshot

pytestmark = pytest.mark.postgres


def reader(database, cluster="sjsu"):
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("scheduler reader", cluster, token, permission="read")
    return {"Authorization": "Bearer " + token}


def test_snapshot_auth_scope_dedup_rollups_and_no_model_side_effects(api, database, publisher):
    headers = {"Authorization": "Bearer " + publisher[0]}
    report = snapshot(time.time() - 1)
    assert api.post("/api/v1/scheduler", json=report.model_dump(mode="json")).status_code == 401
    assert (
        api.post(
            "/api/v1/scheduler", json=report.model_dump(mode="json"), headers=reader(database)
        ).status_code
        == 401
    )
    assert (
        api.post(
            "/api/v1/scheduler",
            json={**report.model_dump(mode="json"), "cluster_id": "other"},
            headers=headers,
        ).status_code
        == 403
    )
    first = api.post("/api/v1/scheduler", json=report.model_dump(mode="json"), headers=headers)
    assert first.status_code == 200, first.text
    assert first.json()["payload_hash"] == report.payload_hash
    assert (
        api.post("/api/v1/scheduler", json=report.model_dump(mode="json"), headers=headers).json()[
            "status"
        ]
        == "duplicate"
    )
    report.nodes[0].allocated_gpus = 1
    assert (
        api.post(
            "/api/v1/scheduler", json=report.model_dump(mode="json"), headers=headers
        ).status_code
        == 409
    )
    report.observed_at += 0.1
    assert (
        api.post(
            "/api/v1/scheduler", json=report.model_dump(mode="json"), headers=headers
        ).status_code
        == 200
    )
    data = api.get("/api/v1/scheduler", headers=reader(database)).json()
    assert data["status"] == "fresh"
    assert len(data["snapshot"]["nodes"]) == 1
    assert data["history"][0]["metrics"]["allocated_gpus"]["mean"] == 0.5
    assert data["history"][0]["metrics"]["allocated_gpus"]["count"] == 2
    assert (
        api.get("/api/v1/scheduler", headers=reader(database, "other")).json()["status"]
        == "missing"
    )
    assert api.get("/api/v1/scheduler", headers=headers).status_code == 401
    with database.connect() as c:
        assert c.scalar(select(func.count()).select_from(PredictionRecord)) == 0
        assert c.scalar(select(func.count()).select_from(Run)) == 0


def test_concurrent_receipts_and_delayed_delivery_preserve_latest(database, publisher):
    store = BatchStore(database)
    owner = store.authenticate(publisher[0])
    now = time.time()
    report = snapshot(now)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(lambda _: scheduler.accept(database, owner, report), range(3)))
    assert sorted(r["status"] for r in result) == ["accepted", "duplicate", "duplicate"]
    old = report.model_copy(update={"observed_at": report.observed_at - 0.01})
    if int(old.observed_at / 300) == int(report.observed_at / 300):
        assert scheduler.accept(database, owner, old)["status"] == "superseded"
    with database.connect() as c:
        assert c.scalar(select(func.count()).select_from(SchedulerBucket)) == 1
    with pytest.raises(ValueError):
        scheduler.accept(database, owner, snapshot(now + 100))
    stale = report.model_copy(update={"observed_at": now - 600})
    scheduler.accept(database, owner, stale)
    assert scheduler.overview(database, "sjsu")["snapshot"]["observed_at"] == now


def test_old_feed_is_marked_stale_without_erasing_inventory(database, publisher, monkeypatch):
    owner = BatchStore(database).authenticate(publisher[0])
    now = time.time()
    scheduler.accept(database, owner, snapshot(now))
    monkeypatch.setattr(scheduler.time, "time", lambda: now + 181)
    view = scheduler.overview(database, "sjsu")
    assert view["status"] == "stale" and len(view["snapshot"]["nodes"]) == 1
