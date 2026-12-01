import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from lens.contracts import TrainingProgressBatch, parse_batch


def test_progress_round_trip_hash_and_cross_rank_identity(progress_payload):
    first = parse_batch(json.dumps(progress_payload).encode())
    assert isinstance(first, TrainingProgressBatch)
    assert parse_batch(first.model_dump_json().encode()) == first
    progress_payload["created_at"] += 10
    progress_payload["expected_ranks"].reverse()
    assert parse_batch(json.dumps(progress_payload).encode()).payload_hash == first.payload_hash
    event = deepcopy(progress_payload["events"][0])
    event.update(rank=1, node_id="g9", event_id="rank-1-step-1")
    progress_payload["events"].append(event)
    assert len(TrainingProgressBatch.model_validate(progress_payload).events) == 2
    assert parse_batch(json.dumps(progress_payload).encode()).payload_hash != first.payload_hash


@pytest.mark.parametrize(
    "change",
    [
        {"duration_ms": 0.0},
        {"duration_ms": float("nan")},
        {"completed_at": 100.3},
        {"started_at": 99.0},
        {"items_processed": True},
        {"step_sequence": 0},
        {"node_id": "g9"},
        {"rank": 2},
        {"completed_at": 105.0},
    ],
)
def test_progress_rejects_impossible_or_misaligned_events(progress_payload, change):
    progress_payload["events"][0].update(change)
    with pytest.raises(ValidationError):
        TrainingProgressBatch.model_validate(progress_payload)


def test_duplicate_rank_step_and_incomplete_placement_are_rejected(progress_payload):
    duplicate = deepcopy(progress_payload["events"][0])
    duplicate["event_id"] = "different-id"
    progress_payload["events"].append(duplicate)
    with pytest.raises(ValidationError, match="unique identities"):
        TrainingProgressBatch.model_validate(progress_payload)
    progress_payload["events"].pop()
    progress_payload["expected_ranks"][1]["rank"] = 2
    with pytest.raises(ValidationError, match="Declare each rank"):
        TrainingProgressBatch.model_validate(progress_payload)
