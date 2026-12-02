import json

import pytest
from fastapi.testclient import TestClient

from lens.api.app import create_app
from lens.contracts.telemetry import MAX_BODY_BYTES
from lens.settings import Settings


@pytest.fixture
def client():
    settings = Settings("postgresql+psycopg://unavailable:unused@127.0.0.1:1/lens_unavailable_test")
    with TestClient(create_app(settings)) as client:
        yield client


def test_liveness_does_not_require_a_database_and_ingestion_requires_auth(client, batch_payload):
    assert client.get("/health/live").json() == {"status": "ok"}
    response = client.post("/api/v1/batches", json=batch_payload)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_database_unavailability_is_retryable_without_connection_details(client, batch_payload):
    ready = client.get("/health/ready")
    assert ready.status_code == 503
    response = client.post(
        "/api/v1/batches", json=batch_payload, headers={"Authorization": "Bearer " + "x" * 43}
    )
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert "unavailable:unused" not in response.text


@pytest.mark.parametrize("body", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}', b"[]"])
def test_api_uses_strict_json_parsing(client, body):
    response = client.post(
        "/api/v1/batches", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_request_limit_checks_actual_bytes_not_just_declared_length(client):
    response = client.post(
        "/api/v1/batches",
        content=b" " * (MAX_BODY_BYTES + 1),
        headers={"Content-Type": "application/json", "Content-Length": "1"},
    )
    assert response.status_code == 413


def test_chunked_request_limit(client):
    response = client.post(
        "/api/v1/batches",
        content=iter([b" " * MAX_BODY_BYTES, b" "]),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


@pytest.mark.parametrize(("length", "status"), [("-1", 400), ("9" * 5000, 413)])
def test_malformed_or_unbounded_content_length_is_rejected(client, length, status):
    response = client.post(
        "/api/v1/batches",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": length},
    )
    assert response.status_code == status


def test_wrong_content_type_and_compression_are_rejected(client, batch_payload):
    assert client.post("/api/v1/batches", content=json.dumps(batch_payload)).status_code == 415
    assert (
        client.post(
            "/api/v1/batches", json=batch_payload, headers={"Content-Encoding": "gzip"}
        ).status_code
        == 415
    )


def test_openapi_includes_contract_and_bearer_auth(client):
    spec = client.get("/openapi.json").json()
    endpoint = spec["paths"]["/api/v1/batches"]["post"]
    schema = endpoint["requestBody"]["content"]["application/json"]["schema"]
    assert schema["discriminator"]["propertyName"] == "schema_version"
    assert set(schema["discriminator"]["mapping"]) == {
        "telemetry-v1",
        "telemetry-v2",
        "training-progress-v1",
    }
    assert {item["$ref"].rsplit("/", 1)[-1] for item in schema["oneOf"]} == {
        "TelemetryBatch",
        "TelemetryBatchV2",
        "TrainingProgressBatch",
    }
    assert endpoint["security"] == [{"HTTPBearer": []}]


def test_configuration_rejects_implicit_or_non_postgresql_connections(monkeypatch, tmp_path):
    monkeypatch.delenv("LENS_DATABASE_URL", raising=False)
    monkeypatch.delenv("LENS_DATABASE_URL_FILE", raising=False)
    with pytest.raises(ValueError, match="exactly one"):
        Settings.from_env()
    with pytest.raises(ValueError, match="postgresql"):
        Settings("sqlite:///local.db")
    path = tmp_path / "url"
    path.write_text("postgresql+psycopg://lens:secret@localhost/lens\n")
    monkeypatch.setenv("LENS_DATABASE_URL_FILE", str(path))
    assert Settings.from_env().database_url.endswith("/lens")
    assert "secret" not in repr(Settings.from_env())
    monkeypatch.setenv("LENS_DATABASE_URL", "also-configured")
    with pytest.raises(ValueError, match="exactly one"):
        Settings.from_env()
