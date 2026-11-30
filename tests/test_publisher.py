import io
from urllib.error import HTTPError

import pytest

from lens.contracts import BatchReceipt, TelemetryBatch
from lens.publisher import DeliveryError, Publisher, exclusive_state, post_batch, validate_endpoint


def receipt(batch, status="accepted"):
    return BatchReceipt(
        **batch.identity.model_dump(),
        persisted=True,
        status=status,
        payload_hash=batch.payload_hash,
        received_at=200.0,
    )


def test_receipt_ledger_survives_restart_without_reposting(tmp_path, batch_payload):
    batch = TelemetryBatch.model_validate(batch_payload)
    calls = []

    def send(endpoint, token, value):
        calls.append(value)
        return receipt(value)

    token = tmp_path / "token"
    token.write_text("x" * 43)
    endpoint = "https://example.test/api/v1/batches"
    first = Publisher(endpoint, token, tmp_path / "state.db", send=send)
    assert first.deliver(batch) == "accepted"
    first.close()
    second = Publisher(endpoint, token, tmp_path / "state.db", send=send)
    assert second.deliver(batch) == "already_acknowledged"
    assert len(calls) == 1
    changed = batch.model_copy(deep=True)
    changed.samples[0].gpu_util_pct = 1.0
    with pytest.raises(DeliveryError, match="different content"):
        second.deliver(changed)
    second.close()


def test_lost_ack_is_retried_and_not_saved_locally(tmp_path, batch_payload):
    batch = TelemetryBatch.model_validate(batch_payload)
    token = tmp_path / "token"
    token.write_text("x" * 43)

    def lost(*args):
        raise DeliveryError("lost ack", retryable=True)

    publisher = Publisher(
        "https://example.test/api/v1/batches", token, tmp_path / "state.db", send=lost
    )
    with pytest.raises(DeliveryError):
        publisher.deliver(batch)
    assert publisher.connection.execute("SELECT count(*) FROM acknowledgements").fetchone()[0] == 0
    publisher.send = lambda endpoint, token, value: receipt(value, "duplicate")
    assert publisher.deliver(batch) == "duplicate"
    publisher.close()


def test_transport_rejects_mismatched_receipts_and_never_exposes_auth_error_body(
    monkeypatch, batch_payload
):
    import lens.publisher as module

    batch = TelemetryBatch.model_validate(batch_payload)
    token = "x" * 43

    class Response(io.BytesIO):
        status = 202

    class Opener:
        def open(self, request, **kwargs):
            changed = receipt(batch).model_copy(update={"payload_hash": "0" * 64})
            return Response(changed.model_dump_json().encode())

    monkeypatch.setattr(module, "build_opener", lambda *args: Opener())
    with pytest.raises(DeliveryError, match="matching durable receipt"):
        post_batch("https://example.test/api/v1/batches", token, batch)

    class Rejected:
        def open(self, request, **kwargs):
            raise HTTPError(request.full_url, 401, token, {}, io.BytesIO(token.encode()))

    monkeypatch.setattr(module, "build_opener", lambda *args: Rejected())
    with pytest.raises(DeliveryError) as error:
        post_batch("https://example.test/api/v1/batches", token, batch)
    assert token not in str(error.value)
    assert not error.value.retryable


def test_process_lock_rejects_concurrent_publisher(tmp_path):
    path = tmp_path / "state.db"
    with exclusive_state(path), pytest.raises(ValueError, match="Another process"):
        with exclusive_state(path):
            pytest.fail("Second process guard was acquired")


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.test/api/v1/batches",
        "https://u:p@example.test/api/v1/batches",
        "https://example.test/api/v1/batches?token=secret",
        "https://example.test/other",
    ],
)
def test_transport_rejects_insecure_or_credential_bearing_endpoints(endpoint):
    with pytest.raises(ValueError):
        validate_endpoint(endpoint)
