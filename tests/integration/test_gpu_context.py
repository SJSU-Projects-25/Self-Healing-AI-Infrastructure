import json
import secrets
from copy import deepcopy

import pytest
from alembic import command
from sqlalchemy import select

from lens.contracts import BatchReceipt, parse_batch
from lens.storage.ingestion import BatchStore
from lens.storage.models import BatchRecord, SampleRecord

from .conftest import migration_config

pytestmark = pytest.mark.postgres


def test_v2_ingestion_inventory_quality_and_migration_restore(
    api, database, publisher, batch_payload
):
    payload = deepcopy(batch_payload)
    payload["schema_version"] = "telemetry-v2"
    template = payload["samples"][0]
    payload["samples"] = []
    # Capacity changes between observations; peak-used / peak-capacity would give 50%,
    # while the correctly matched peak ratio is 75%.
    for index, (used, capacity, flagged, capacity_quality) in enumerate(
        [
            (3072.0, 4096.0, False, None),
            (4096.0, 8192.0, False, None),
            (8192.0, 8192.0, True, None),
            (8192.0, 8192.0, False, "read_error"),
            (8192.0, None, False, "not_collected"),
        ]
    ):
        row = deepcopy(template)
        row.update(
            sample_id=f"context-{index}",
            sample_sequence=index,
            timestamp=100.5 + index,
            gpu_mem_used_mb=used,
        )
        row["gpu_context"] = {
            "uuid": f"GPU-device-{index % 2}",
            "model": "Fixture GPU",
            "memory_total_mib": capacity,
            "memory_quality": capacity_quality,
        }
        if flagged:
            row["quality"]["gpu_mem_used_mb"] = "read_error"
        payload["samples"].append(row)
    headers = {"Authorization": "Bearer " + publisher[0]}
    response = api.post("/api/v1/batches", json=payload, headers=headers)
    assert response.status_code == 202, response.text
    receipt = BatchReceipt.model_validate(response.json())
    assert receipt.matches(parse_batch(json.dumps(payload).encode()))
    assert api.post("/api/v1/batches", json=payload, headers=headers).status_code == 200
    token = secrets.token_urlsafe(32)
    store = BatchStore(database)
    store.create_publisher("context reader", "sjsu", token, permission="read")
    reader_headers = {"Authorization": "Bearer " + token}

    def investigate(start=100.0, end=105.0):
        response = api.get(
            "/api/v1/runs/example-run/investigation",
            params={"start": start, "end": end},
            headers=reader_headers,
        )
        assert response.status_code == 200, response.text
        return response.json()["sources"][0]

    summary = investigate()
    assert summary["gpu_models"] == ["Fixture GPU"]
    assert summary["gpu_uuids"] == ["GPU-device-0", "GPU-device-1"]
    assert summary["capacity_count"] == 3
    assert summary["capacity_min_mib"] == 4096.0
    assert summary["capacity_max_mib"] == 8192.0
    assert summary["memory_pct_count"] == 2
    assert summary["memory_peak_pct"] == 75.0
    assert investigate(101.0, 102.0)["memory_peak_pct"] == 50.0

    # New device context cannot overwrite a previously accepted observation.
    conflicting = deepcopy(payload)
    conflicting["batch_sequence"] = 2
    conflicting["samples"][0]["gpu_context"]["model"] = "Changed GPU"
    assert api.post("/api/v1/batches", json=conflicting, headers=headers).status_code == 409
    with database.begin() as connection:
        before = connection.execute(select(BatchRecord.payload_hash)).scalars().all()
        command.downgrade(migration_config(connection), "0002_telemetry_queries")
        command.upgrade(migration_config(connection), "head")
        assert connection.execute(select(BatchRecord.payload_hash)).scalars().all() == before
        assert len(connection.execute(select(SampleRecord.gpu_context)).scalars().all()) == 5
    assert investigate() == summary


def test_v1_inventory_remains_unknown(api, database, publisher, batch_payload):
    assert (
        api.post(
            "/api/v1/batches",
            json=batch_payload,
            headers={"Authorization": "Bearer " + publisher[0]},
        ).status_code
        == 202
    )
    token = secrets.token_urlsafe(32)
    BatchStore(database).create_publisher("old capture reader", "sjsu", token, permission="read")
    response = api.get(
        "/api/v1/runs/example-run/investigation",
        params={"start": 100, "end": 105},
        headers={"Authorization": "Bearer " + token},
    )
    assert response.status_code == 200
    summary = response.json()["sources"][0]
    assert summary["gpu_models"] == [] and summary["gpu_uuids"] == []
    assert summary["capacity_count"] == summary["memory_pct_count"] == 0
    assert summary["capacity_max_mib"] is None and summary["memory_peak_pct"] is None
