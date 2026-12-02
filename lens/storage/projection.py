"""Index validated observations without introducing another delivery boundary."""

from sqlalchemy import Connection, select
from sqlalchemy.dialects.postgresql import insert

from lens.contracts import TelemetryBatch
from lens.storage.errors import IngestionConflict
from lens.storage.models import SampleRecord


def project_samples(connection: Connection, batch: TelemetryBatch, run, batch_id) -> dict:
    table = SampleRecord.__table__
    incoming = {}
    for sample in batch.samples:
        values = sample.model_dump(mode="json")
        values.setdefault("gpu_context", None)
        values["measured_at"] = values.pop("timestamp")
        incoming[sample.sample_id] = {**values, "run_pk": run["id"], "first_batch_id": batch_id}
    inserted = connection.execute(
        insert(table)
        .values(list(incoming.values()))
        .on_conflict_do_nothing()
        .returning(table.c.sample_id, table.c.ingest_order)
    ).all()
    if len(inserted) != len(incoming):
        existing = (
            connection.execute(
                select(table).where(table.c.run_pk == run["id"], table.c.sample_id.in_(incoming))
            )
            .mappings()
            .all()
        )
        for row in existing:
            expected = incoming[row["sample_id"]]
            if any(row[key] != value for key, value in expected.items() if key != "first_batch_id"):
                raise IngestionConflict("Sample identity already exists with different content")
        if len(existing) != len(incoming):
            raise IngestionConflict(
                "Source observation or collector sequence has a different sample ID"
            )

    progress = {(item["node_id"], item["gpu_index"]): dict(item) for item in run["source_progress"]}
    first = run["first_measurement_at"]
    last = run["last_measurement_at"]
    order = run["last_ingest_order"]
    for sample_id, ingest_order in inserted:
        row = incoming[sample_id]
        timestamp = row["measured_at"]
        first = timestamp if first is None else min(first, timestamp)
        last = timestamp if last is None else max(last, timestamp)
        order = max(order, ingest_order)
        key = row["node_id"], row["gpu_index"]
        state = progress.setdefault(
            key,
            {
                "node_id": key[0],
                "gpu_index": key[1],
                "sample_count": 0,
                "last_measurement_at": timestamp,
            },
        )
        state["sample_count"] += 1
        state["last_measurement_at"] = max(state["last_measurement_at"], timestamp)
    return {
        "sample_count": run["sample_count"] + len(inserted),
        "batch_count": run["batch_count"] + 1,
        "last_ingest_order": order,
        "first_measurement_at": first,
        "last_measurement_at": last,
        "source_progress": [progress[key] for key in sorted(progress)],
    }
