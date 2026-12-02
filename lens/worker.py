"""Consume durable batches outside HTTP requests and save real model outputs."""

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import and_, func, select

from lens.contracts import TrainingProgressBatch, parse_batch
from lens.inference import VerifiedModel
from lens.settings import Settings
from lens.storage.database import make_engine
from lens.storage.ingestion import BatchStore
from lens.storage.models import BatchRecord, PredictionRecord, SampleRecord, TrainingStepRecord
from lens.storage.worker import LostLease, WorkQueue

logger = logging.getLogger(__name__)


class InferenceWorker:
    def __init__(self, engine, model, *, queue=None):
        self.engine, self.model = engine, model
        self.queue = queue or WorkQueue(engine)
        self.queue.register(model)

    def _stream(self, claim, run, targets):
        samples, steps, predictions = (
            SampleRecord.__table__,
            TrainingStepRecord.__table__,
            PredictionRecord.__table__,
        )
        source = targets[0]
        minimum = min(s["timestamp"] for s in targets)
        maximum = max(s["timestamp"] for s in targets)
        node_sources = [s for s in run["expected_sources"] if s["node_id"] == source["node_id"]]
        ranks = [s for s in run["training_sources"] if s["node_id"] == source["node_id"]]
        single_gpu = len(node_sources) == 1
        with self.engine.connect() as connection:
            existing = set(
                connection.execute(
                    select(predictions.c.sample_id).where(
                        predictions.c.run_pk == run["id"],
                        predictions.c.model_version == self.model.model_version,
                        predictions.c.sample_id.in_([s["sample_id"] for s in targets]),
                    )
                ).scalars()
            )
            target_ids = {s["sample_id"] for s in targets} - existing
            if not target_ids:
                return []
            last = connection.scalar(
                select(func.max(predictions.c.measured_at)).where(
                    predictions.c.run_pk == run["id"],
                    predictions.c.model_version == self.model.model_version,
                    predictions.c.node_id == source["node_id"],
                    predictions.c.gpu_index == source["gpu_index"],
                    predictions.c.collector_session_id == source["collector_session_id"],
                )
            )
            filters = [
                samples.c.run_pk == run["id"],
                samples.c.node_id == source["node_id"],
                samples.c.gpu_index == source["gpu_index"],
                samples.c.collector_session_id == source["collector_session_id"],
                samples.c.ingest_order <= run["last_ingest_order"],
                samples.c.measured_at
                >= minimum
                - self.model.policy["history_seconds"]
                - self.model.policy["max_gap_seconds"],
                samples.c.measured_at <= maximum,
                BatchRecord.processing_status != "failed",
            ]
            rows = (
                connection.execute(
                    select(samples)
                    .join(BatchRecord, BatchRecord.id == samples.c.first_batch_id)
                    .where(*filters)
                    .order_by(samples.c.measured_at, samples.c.sample_id)
                    .limit(self.model.policy["max_context_rows"] + 1)
                )
                .mappings()
                .all()
            )
            # A LATERAL lookup bounds step history to one preceding eligible event per sample.
            step_rows = {}
            if (
                single_gpu
                and len(ranks) == 1
                and rows
                and len(rows) <= self.model.policy["max_context_rows"]
            ):
                previous_step = select(steps.c.duration_ms, steps.c.completed_at).where(
                    steps.c.run_pk == run["id"],
                    steps.c.training_session_id == ranks[0]["training_session_id"],
                    steps.c.rank == ranks[0]["rank"],
                    steps.c.node_id == samples.c.node_id,
                    steps.c.quality == "valid",
                    steps.c.ingest_order <= run["last_progress_order"],
                    steps.c.completed_at <= samples.c.measured_at,
                    steps.c.completed_at
                    >= samples.c.measured_at - self.model.policy["max_step_age_seconds"],
                )
                previous_step = (
                    previous_step.order_by(
                        steps.c.completed_at.desc(), steps.c.step_sequence.desc()
                    )
                    .limit(1)
                    .correlate(samples)
                    .lateral()
                )
                joined = (
                    connection.execute(
                        select(
                            samples.c.sample_id,
                            previous_step.c.duration_ms,
                            previous_step.c.completed_at,
                        )
                        .select_from(
                            samples.join(
                                BatchRecord, BatchRecord.id == samples.c.first_batch_id
                            ).join(previous_step, and_(True))
                        )
                        .where(*filters)
                    )
                    .mappings()
                    .all()
                )
                step_rows = {s["sample_id"]: dict(s) for s in joined}
        base = {s["sample_id"]: s for s in targets}
        if len(rows) > self.model.policy["max_context_rows"]:
            outputs = [
                {
                    "sample_id": sample_id,
                    "status": "unsupported",
                    "reason": "context_budget",
                    "predicted_state": None,
                    "probabilities": None,
                    "step_source": None,
                    "step_observed_at": None,
                    "context_start": None,
                }
                for sample_id in target_ids
            ]
        else:
            prepared = [
                self.model.prepare(
                    {**row, "run_id": run["run_id"]},
                    mode=run["mode"],
                    single_gpu=single_gpu,
                    step=step_rows.get(row["sample_id"]),
                )
                for row in rows
            ]
            outputs = self.model.predict_stream(
                prepared, target_ids=target_ids, last_measured_at=last
            )
        if {r["sample_id"] for r in outputs} != target_ids:
            raise ValueError("Inference did not cover each new source sample")
        return [
            {
                **result,
                "run_pk": run["id"],
                "first_batch_id": claim.batch_id,
                "model_version": self.model.model_version,
                "feature_version": self.model.feature_version,
                **{
                    key: base[result["sample_id"]][key]
                    for key in ("node_id", "gpu_index", "collector_session_id")
                },
                "measured_at": base[result["sample_id"]]["timestamp"],
            }
            for result in outputs
        ]

    def process_once(self):
        claim = self.queue.claim()
        if claim is None:
            return False
        try:
            if claim.attempt > self.queue.max_attempts:
                self.queue.mark_exhausted(claim)
                return True
            run, record = self.queue.load(claim)
            batch = parse_batch(json.dumps(record["payload"]).encode())
            results = []
            if not isinstance(batch, TrainingProgressBatch):
                groups = defaultdict(list)
                for sample in batch.samples:
                    groups[(sample.node_id, sample.gpu_index, sample.collector_session_id)].append(
                        sample.model_dump(mode="json")
                    )
                for targets in groups.values():
                    self.queue.heartbeat(claim)
                    results.extend(self._stream(claim, run, targets))
            # Separate streams can arrive out of order; withhold final missing-step output briefly.
            if (
                run["mode"] == "live"
                and run["training_sources"]
                and (datetime.now(UTC) - record["received_at"]).total_seconds() < 15
                and any(r["reason"] == "completed_step_missing_or_stale" for r in results)
            ):
                self.queue.defer_for_steps(claim)
                return True
            self.queue.finish(claim, results, self.model)
            logger.info(
                "Batch processed",
                extra={"batch_id": str(claim.batch_id), "prediction_records": len(results)},
            )
        except LostLease:
            logger.warning("Discarded work after run lease loss")
        except Exception as error:
            # Log only the type, never raw payloads, credential files or SQL parameters.
            logger.error("Inference attempt failed: %s", type(error).__name__)
            try:
                self.queue.fail(claim)
            except LostLease:
                pass
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once", action="store_true", help="Drain currently eligible work then exit"
    )
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    args = parser.parse_args(argv)
    if not 0.1 <= args.poll_seconds <= 30:
        parser.error("poll-seconds must be between 0.1 and 30")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    logging.basicConfig(level=logging.INFO)
    engine = make_engine(Settings.from_env())
    try:
        if not BatchStore(engine).ready():
            raise ValueError("Migrate the database before starting inference")
        worker = InferenceWorker(engine, VerifiedModel())
        while True:
            if worker.process_once():
                continue
            if args.once:
                return 0
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
