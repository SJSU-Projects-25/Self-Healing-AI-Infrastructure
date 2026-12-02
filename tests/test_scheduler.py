import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from lens.publisher import DeliveryError
from lens.scheduler import normalize
from lens.scheduler_collector import Outbox


def raw_report():
    return dict(
        errors=[],
        warnings=[],
        last_update={"set": True, "infinite": False, "number": 100.0},
        nodes=[
            dict(
                name="g2",
                hostname="g2",
                state=["IDLE"],
                partitions=["gpuqs"],
                tres="cpu=56,gres/gpu=1",
                gres="gpu:p100:1",
                gres_used="gpu:p100:0(IDX:N/A)",
                cpus=56,
                alloc_cpus=0,
                real_memory=250000,
                alloc_memory=0,
                cpu_load=195,
                free_mem={"set": True, "infinite": False, "number": 12345},
                boot_time={"set": False, "infinite": False, "number": 0},
                reason="",
            )
        ],
    )


def snapshot(observed=1000.0):
    return normalize(
        raw_report(),
        cluster_id="sjsu",
        observed_at=observed,
        hostname_suffix="hpc.coe",
        queue="RUNNING|g2\nPENDING|(Resources)\n",
    )


def test_units_unknowns_aliases_and_offline_measurements():
    raw = raw_report()
    report = snapshot()
    node = report.nodes[0]
    assert node.reported_cpu_load == 1.95
    assert node.reported_free_memory_mb == 12345
    assert node.allocated_gpus == 0 and node.configured_gpus == 1
    assert node.aliases == ["g2", "g2.hpc.coe"]
    assert report.jobs == {"RUNNING": 1, "PENDING": 1} and report.pending_reasons == {
        "Resources": 1
    }
    raw["nodes"][0]["state"] = ["DOWN", "NOT_RESPONDING"]
    node = normalize(raw, cluster_id="sjsu", observed_at=1000.0).nodes[0]
    assert node.reported_cpu_load is node.reported_free_memory_mb is None
    raw["nodes"][0].update(
        state=["IDLE"],
        tres="",
        gres_used="",
        free_mem={"set": False, "infinite": False, "number": 999},
        cpu_load=4294967294,
    )
    node = normalize(raw, cluster_id="sjsu", observed_at=1000.0).nodes[0]
    assert node.configured_gpus is node.allocated_gpus is None
    assert node.reported_cpu_load is node.reported_free_memory_mb is None


def test_partial_or_ambiguous_inventory_is_rejected():
    raw = raw_report()
    raw["errors"] = [{"error": "partial"}]
    with pytest.raises(ValueError):
        normalize(raw, cluster_id="sjsu", observed_at=1000.0)
    raw["errors"] = []
    raw["nodes"].append(deepcopy(raw["nodes"][0]))
    with pytest.raises(ValidationError, match="overlap"):
        normalize(raw, cluster_id="sjsu", observed_at=1000.0)


def test_outbox_survives_lost_reply_and_restart_and_expires_old_data(tmp_path):
    path = tmp_path / "scheduler.db"
    outbox = Outbox(path)
    original = snapshot()
    outbox.enqueue(original, 1000)

    def lost(*args):
        raise DeliveryError("lost reply", retryable=True)

    with pytest.raises(DeliveryError):
        outbox.deliver_once("unused", "unused", send=lost)
    outbox.close()
    outbox = Outbox(path)
    received = []
    assert outbox.deliver_once(
        "unused", "unused", send=lambda e, t, s: received.append(s.snapshot_id)
    )
    assert received == [original.snapshot_id]
    assert not outbox.deliver_once("unused", "unused")
    outbox.enqueue(snapshot(1001.0), 1001)
    outbox.maintain(5000)
    assert outbox.dropped == 1
    assert not outbox.connection.execute("SELECT 1 FROM pending").fetchone()
    outbox.close()


def test_outbox_byte_budget_evicts_oldest_and_keeps_loss_counter(tmp_path):
    one = snapshot()
    size = len(one.model_dump_json().encode())
    outbox = Outbox(tmp_path / "scheduler.db", payload_budget=size + 20)
    outbox.enqueue(one, 1000)
    outbox.enqueue(snapshot(1001.0), 1001)
    rows = outbox.connection.execute("SELECT payload FROM pending").fetchall()
    assert len(rows) == 1 and json.loads(rows[0][0])["observed_at"] == 1001
    assert outbox.dropped == 1
    outbox.close()


def test_publisher_matches_receipts_and_redacts_auth_failure(tmp_path, monkeypatch):
    import io
    from urllib.error import HTTPError

    from lens import scheduler_collector as module

    token = tmp_path / "token"
    token.write_text("x" * 43)
    report = snapshot()

    class Response(io.BytesIO):
        status = 200

    class Wrong:
        def open(self, *args, **kwargs):
            return Response(
                json.dumps(
                    dict(
                        cluster_id="sjsu",
                        snapshot_id=report.snapshot_id,
                        payload_hash="0" * 64,
                        status="accepted",
                    )
                ).encode()
            )

    monkeypatch.setattr(module, "build_opener", lambda *args: Wrong())
    with pytest.raises(DeliveryError, match="retained"):
        module.publish("https://example.test/api/v1/scheduler", token, report)

    class Rejected:
        def open(self, request, **kwargs):
            raise HTTPError(request.full_url, 401, "x" * 43, {}, io.BytesIO(b"private response"))

    monkeypatch.setattr(module, "build_opener", lambda *args: Rejected())
    with pytest.raises(DeliveryError, match="401") as error:
        module.publish("https://example.test/api/v1/scheduler", token, report)
    assert "x" * 43 not in str(error.value)
    assert "private response" not in str(error.value)
