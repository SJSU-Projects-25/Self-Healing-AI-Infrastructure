import hashlib
import json

import pandas as pd
import pytest

from lens.inference import ROOT, VerifiedModel

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def model():
    return VerifiedModel()


def observations(model, *, count=80, gap_at=None):
    rows = []
    for i in range(count):
        timestamp = 100.5 + i * 0.5 + (10 if gap_at is not None and i >= gap_at else 0)
        row = dict(
            sample_id=f"s-{i}",
            collector_session_id="collector",
            node_id="g8",
            gpu_index=0,
            sample_sequence=i,
            run_id="test",
            measured_at=timestamp,
            polling_interval_actual=0.5,
            gpu_util_pct=60.0 + i % 5,
            gpu_mem_used_mb=1024.0,
            ddp_step_time_ms=20.0 + i % 7,
            step_time_observed_at=timestamp - 0.1,
            quality={},
        )
        for name in (
            "ib_port_xmit_data_delta",
            "ib_port_rcv_data_delta",
            "ib_port_xmit_packets_delta",
            "ib_port_rcv_packets_delta",
            "ib_port_xmit_wait_delta",
            "ib_port_xmit_discards_delta",
            "ib_sq_num_rnr_delta",
            "ib_sq_num_to_delta",
        ):
            row[name] = 1.0
        rows.append(model.prepare(row, mode="live", single_gpu=True))
    return rows


def test_saved_serving_bundle_reproduces_fixture_without_changing_frozen_baseline(model):
    manifest = model.manifest
    path = ROOT / manifest["qualification"]["fixture"]
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() == manifest["qualification"]["fixture_sha256"]
    )
    frame = pd.read_csv(path)
    predicted = model.classify(model.model, frame)
    assert predicted["predicted_class"].tolist() == frame["expected_class"].tolist()
    assert (
        predicted["predicted_state"].value_counts().to_dict()
        == manifest["qualification"]["expected_states"]
    )
    assert manifest["stage"] == "experimental"
    assert (
        json.loads((ROOT / "model/baseline-manifest.json").read_text())["sha256"][
            "model/health_random_forest.joblib"
        ]
        != manifest["sha256"]["model/health_random_forest.joblib"]
    )


def test_changed_bundle_is_rejected_before_loading_pickle(tmp_path):
    manifest = json.loads((ROOT / "model/serving-manifest.json").read_text())
    manifest["sha256"] = {"tampered.joblib": "0" * 64}
    (tmp_path / "tampered.joblib").write_bytes(b"not a model")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum mismatch"):
        VerifiedModel(tmp_path, tmp_path / "manifest.json")


def test_inference_waits_for_history_and_never_changes_earlier_outputs(model):
    rows = observations(model)
    ids = {r["sample_id"] for r in rows}
    short = model.predict_stream(rows[:65], target_ids=ids)
    full = model.predict_stream(rows, target_ids=ids)
    assert short == full[:65]
    assert all(r["status"] == "warming_up" for r in full[:60])
    assert all(r["status"] == "predicted" for r in full[60:])
    assert all(abs(sum(r["probabilities"].values()) - 1) < 1e-6 for r in full[60:])
    # Limited context plus the predecessor must reproduce the full stream.
    limited = model.predict_stream(rows[15:], target_ids={r["sample_id"] for r in rows[78:]})
    assert [{k: v for k, v in r.items() if k != "context_start"} for r in limited] == [
        {k: v for k, v in r.items() if k != "context_start"} for r in full[78:]
    ]


def test_gaps_missing_inputs_and_late_rows_do_not_become_healthy(model):
    rows = observations(model, gap_at=65)
    outputs = model.predict_stream(rows, target_ids={r["sample_id"] for r in rows})
    assert all(r["status"] == "warming_up" for r in outputs[65:])
    rows = observations(model)
    rows[70]["problem"] = ("unavailable", "missing_or_flagged_gpu_util_pct")
    outputs = model.predict_stream(rows, target_ids={r["sample_id"] for r in rows})
    assert outputs[70]["probabilities"] is None
    assert all(r["status"] == "warming_up" for r in outputs[71:])
    late = model.predict_stream(observations(model), target_ids={"s-79"}, last_measured_at=150.0)
    assert late[0]["status"] == "late_data" and late[0]["predicted_state"] is None


def test_live_step_alignment_cannot_use_future_or_stale_events(model):
    prepared = observations(model, count=1)[0]
    row = {
        **prepared,
        "ddp_step_time_ms": None,
        "quality": {"ddp_step_time_ms": "not_collected"},
        "step_time_observed_at": None,
    }
    future = model.prepare(
        row, mode="live", single_gpu=True, step={"completed_at": 101.0, "duration_ms": 25.0}
    )
    assert future["problem"][0] == "unavailable"
    eligible = model.prepare(
        row, mode="live", single_gpu=True, step={"completed_at": 100.4, "duration_ms": 25.0}
    )
    assert eligible["problem"] is None and eligible["step_source"] == "completed_step"
    assert eligible["ddp_step_time_ms"] == 25.0
    assert model.prepare(row, mode="live", single_gpu=False)["problem"][0] == "unsupported"
