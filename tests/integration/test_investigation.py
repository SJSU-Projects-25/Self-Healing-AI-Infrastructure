import secrets
from copy import deepcopy

import pytest

from lens.contracts import TelemetryBatch
from lens.storage.ingestion import BatchStore

pytestmark = pytest.mark.postgres


def test_investigation_explains_peers_and_quality_without_inventing_causality(
    api, database, publisher, batch_payload
):
    payload = deepcopy(batch_payload)
    sources = [{"node_id": "g8", "gpu_index": 0}, {"node_id": "g9", "gpu_index": 0}]
    payload.update(
        window_end=110.0,
        expected_sources=sources,
        source_status=[{**s, "status": "complete"} for s in sources],
    )
    template = payload["samples"][0]
    payload["samples"] = []
    for sequence in range(20):
        for source in sources:
            row = deepcopy(template)
            row.update(
                source,
                sample_id=f"{source['node_id']}-{sequence}",
                sample_sequence=sequence,
                timestamp=100.1 + sequence * 0.25,
                step_time_observed_at=None,
                ddp_step_time_ms=None,
                quality={"ddp_step_time_ms": "not_collected"},
                gpu_util_pct=95.0 if source["node_id"] == "g8" else 5.0,
                polling_interval_actual=0.25,
                ib_port_xmit_packets_delta=25.0,
            )
            payload["samples"].append(row)
    # Flagged non-null measurements must not enter statistics or peer comparison.
    payload["samples"][0]["quality"]["gpu_util_pct"] = "read_error"
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(payload), store.authenticate(publisher[0]))
    token = secrets.token_urlsafe(32)
    store.create_publisher("reader", "sjsu", token, permission="read")
    headers = {"Authorization": "Bearer " + token}
    path = "/api/v1/runs/example-run/investigation"
    response = api.get(path, params={"start": 100, "end": 110, "bins": 10}, headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["samples"] == 40 and body["gpu_count"] == 39
    assert body["sources"][0]["packets_mean"] == 100.0
    assert body["step_count"] == 0
    assert body["peer_spread"]["max_pp"] == 90.0
    assert body["peer_spread"]["divergent_buckets"] == 5
    assert {finding["id"] for finding in body["findings"]} == {
        "peer-spread",
        "low-activity",
        "step-gap",
    }
    assert all(point["step"] is None for point in body["points"])
    filtered = api.get(
        path, params={"start": 100, "end": 110, "node_id": "g9"}, headers=headers
    ).json()
    assert filtered["samples"] == 20
    assert filtered["peer_spread"]["max_pp"] is None
    assert filtered["low_pct"] == 100.0
    assert (
        api.get(
            path,
            params={"start": 100, "end": 110},
            headers={"Authorization": "Bearer " + publisher[0]},
        ).status_code
        == 401
    )
    other = secrets.token_urlsafe(32)
    store.create_publisher("other", "other-cluster", other, permission="read")
    assert (
        api.get(
            path, params={"start": 100, "end": 110}, headers={"Authorization": "Bearer " + other}
        ).status_code
        == 404
    )


def test_investigation_empty_window_preserves_unknowns(api, database, publisher, batch_payload):
    store = BatchStore(database)
    store.accept(TelemetryBatch.model_validate(batch_payload), store.authenticate(publisher[0]))
    token = secrets.token_urlsafe(32)
    store.create_publisher("reader", "sjsu", token, permission="read")
    response = api.get(
        "/api/v1/runs/example-run/investigation",
        params={"start": 200, "end": 210},
        headers={"Authorization": "Bearer " + token},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["samples"] == 0
    assert body["low_pct"] is None and body["gpu_mean"] is None
    assert body["findings"] == []
    assert body["missing_sources"] == ["g8 / GPU 0"]
