import csv

import pytest
from sqlalchemy import func, select

from lens.collection import BatchProducer
from lens.contracts import BatchReceipt, parse_batch
from lens.publisher import DeliveryError, Publisher
from lens.storage.models import BatchRecord, SampleRecord

pytestmark = pytest.mark.postgres


def test_csv_delivery_recovers_when_reply_is_lost_after_database_commit(
    api, database, publisher, tmp_path
):
    source = tmp_path / "telemetry_g8.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "node_id", "job_id", "gpu_index", "gpu_util_pct"])
        writer.writerow([100.5, "g8", "job", 0, 90])
    output = tmp_path / "batches"
    producer = BatchProducer(
        tmp_path / "producer.db",
        output,
        cluster_id="sjsu",
        run_id="csv-delivery-test",
        job_id="job",
        sources=[{"node_id": "g8", "gpu_index": 0}],
    )
    producer.read_file(source)
    producer.produce(now=110.0, final=True)
    producer.close()
    batch = parse_batch(next(output.glob("batch_*.json")).read_bytes())
    token = tmp_path / "token"
    token.write_text(publisher[0])
    statuses = []

    def send(endpoint, credential, value):
        response = api.post(
            "/api/v1/batches",
            json=value.model_dump(mode="json"),
            headers={"Authorization": "Bearer " + credential},
        )
        statuses.append(response.status_code)
        assert response.status_code in (200, 202)
        if len(statuses) == 1:
            raise DeliveryError("Simulated reply lost after commit", retryable=True)
        result = BatchReceipt.model_validate(response.json())
        assert result.matches(value)
        return result

    state = tmp_path / "publisher.db"
    first = Publisher("https://example.test/api/v1/batches", token, state, send=send)
    with pytest.raises(DeliveryError):
        first.deliver(batch)
    first.close()
    resumed = Publisher("https://example.test/api/v1/batches", token, state, send=send)
    assert resumed.deliver(batch) == "duplicate"
    assert resumed.deliver(batch) == "already_acknowledged"
    resumed.close()
    assert statuses == [202, 200]
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(BatchRecord)) == 1
        assert connection.scalar(select(func.count()).select_from(SampleRecord)) == 1
