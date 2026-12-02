import pytest
from sqlalchemy import func, select

from lens.collection import BatchProducer
from lens.contracts import BatchReceipt, parse_batch
from lens.publisher import DeliveryError, Publisher
from lens.recording import SegmentedRecording, retire_segments
from lens.spool import RollingSpool
from lens.storage.models import BatchRecord, SampleRecord

pytestmark = pytest.mark.postgres


@pytest.mark.parametrize("segmented", [False, True])
def test_rolling_delivery_recovers_lost_commit_receipt_without_duplicate_samples(
    api, publisher, database, tmp_path, segmented
):
    token, _ = publisher
    token_file = tmp_path / "token"
    token_file.write_text(token)
    path = tmp_path / "telemetry_g8.csv"
    path.write_text("timestamp,node_id,job_id,gpu_index,gpu_util_pct\n100.5,g8,42,0,90\n")
    if segmented:
        header, record = path.read_text().splitlines(keepends=True)
        path.unlink()
        raw = SegmentedRecording(path, header=header)
        raw.write(record)
        raw.close()
        path = next(raw.root.glob("*.csv"))
    settings = dict(
        cluster_id="sjsu",
        run_id="rolling",
        job_id="42",
        sources=[{"node_id": "g8", "gpu_index": 0}],
    )
    statuses = []

    def send(endpoint, secret, batch):
        response = api.post(
            "/api/v1/batches",
            content=batch.model_dump_json(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + secret,
            },
        )
        statuses.append(response.status_code)
        assert response.status_code in (200, 202)
        if len(statuses) == 1:
            raise DeliveryError("reply lost after PostgreSQL commit", retryable=True)
        return BatchReceipt.model_validate(response.json())

    for attempt in range(2):
        source = BatchProducer(tmp_path / "source.db", tmp_path / "out", **settings)
        sender = Publisher(
            "https://example.test/api/v1/batches", token_file, tmp_path / "publisher.db", send=send
        )
        try:
            spool = RollingSpool([source], sender)
            if path.exists():
                source.read_file(path)
            source.produce(now=110)
            if segmented:
                retire_segments(source, tmp_path)
                assert not path.exists()
            row = source.connection.execute("SELECT payload FROM outbox").fetchone()
            batch = parse_batch(row[0].encode())
            if attempt == 0:
                with pytest.raises(DeliveryError):
                    spool.deliver(source, batch)
                assert list(source.output.glob("batch_*.json"))
            else:
                assert spool.deliver(source, batch) == "duplicate"
                assert not list(source.output.glob("batch_*.json"))
                assert source.outbox.stats()["acknowledged"]["records"] == 1
        finally:
            source.close()
            sender.close()
    assert statuses == [202, 200]
    with database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(BatchRecord)) == 1
        assert connection.scalar(select(func.count()).select_from(SampleRecord)) == 1
