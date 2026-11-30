from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest
from streamlit.testing.v1 import AppTest

from lens.contracts.queries import RunDetail, RunPage, SeriesResponse
from lens.dashboard import client as client_module
from lens.dashboard.client import DashboardError, TelemetryClient
from lens.dashboard.monitoring import chart


@pytest.fixture
def run_data():
    return {
        "cluster_id": "sjsu",
        "run_id": "recording",
        "job_id": "job-1",
        "mode": "replay",
        "created_at": 200.0,
        "last_received_at": 200.0,
        "first_measurement_at": 100.0,
        "last_measurement_at": 150.0,
        "sample_count": 50,
        "batch_count": 5,
        "data_status": "replay",
        "sources": [
            {
                "node_id": "g8",
                "gpu_index": 0,
                "sample_count": 50,
                "last_measurement_at": 150.0,
                "data_status": "replay",
            }
        ],
    }


@pytest.fixture
def fake_client(run_data):
    class FakeClient:
        filters = None

        def runs(self, **kwargs):
            return RunPage(server_time=300.0, items=[run_data], next_cursor=None)

        def run(self, run_id):
            return RunDetail(server_time=300.0, run=run_data)

        def series(self, run_id, **filters):
            self.filters = filters
            metrics = {
                name: {"mean": 50.0, "min": 5.0, "max": 95.0, "count": 50}
                for name in (
                    "gpu_util_pct",
                    "gpu_mem_used_mb",
                    "ib_port_xmit_wait_delta",
                    "ddp_step_time_ms",
                    "ib_port_xmit_data_delta",
                )
            }
            return SeriesResponse(
                run_id=run_id,
                start=filters["start"],
                end=filters["end"],
                snapshot=50,
                bucket_seconds=1.0,
                max_points=600,
                points=[
                    {
                        "timestamp": 125.0,
                        "node_id": "g8",
                        "gpu_index": 0,
                        "sample_count": 50,
                        "metrics": metrics,
                    }
                ],
                stats={
                    "sample_count": 50,
                    "flagged_sample_count": 3,
                    "legacy_step_alignment_count": 3,
                    "step_p95_ms": 90.0,
                    "metrics": metrics,
                },
            )

    return FakeClient()


def app():
    return AppTest.from_string(
        "from lens.dashboard.monitoring import render_monitoring\nrender_monitoring()"
    )


def test_monitoring_shows_recorded_metrics_quality_and_sends_source_filters(fake_client):
    with patch("lens.dashboard.monitoring.TelemetryClient", return_value=fake_client):
        page = app().run()
        assert not page.exception
        assert page.metric[0].value == "50"
        assert page.metric[2].value == "90.0 ms"
        assert any("unknown causal alignment" in item.value for item in page.warning)
        assert any("Recorded telemetry" in item.value for item in page.info)
        next(item for item in page.selectbox if item.label == "Node").select("g8").run()
        next(item for item in page.selectbox if item.label == "GPU").select(0).run()
        assert not page.exception
        assert fake_client.filters["node_id"] == "g8"
        assert fake_client.filters["gpu_index"] == 0
        assert fake_client.filters["end"] == pytest.approx(150.001)
        next(item for item in page.radio if item.label == "Window position").set_value(
            "Choose end time"
        ).run()
        assert not page.exception
        assert fake_client.filters["end"] == 151.0


def test_monitoring_empty_and_connection_error_are_actionable(fake_client):
    with (
        patch("lens.dashboard.monitoring.TelemetryClient", return_value=fake_client),
        patch.object(
            fake_client, "runs", return_value=RunPage(server_time=300.0, items=[], next_cursor=None)
        ),
    ):
        page = app().run()
        assert not page.exception
        assert "No runs received" in page.info[0].value
    with patch(
        "lens.dashboard.monitoring.TelemetryClient",
        side_effect=DashboardError("Cannot reach the telemetry API."),
    ):
        page = app().run()
        assert not page.exception
        assert "Cannot reach" in page.error[0].value


def test_live_staleness_uses_server_time_and_no_data_is_explicit(fake_client, run_data):
    run_data.update(mode="live", data_status="stale")
    run_data["sources"][0]["data_status"] = "stale"
    with patch("lens.dashboard.monitoring.TelemetryClient", return_value=fake_client):
        page = app().run()
        assert not page.exception
        assert "Measurements are stale" in page.warning[0].value
        assert fake_client.filters["end"] == 300.0
        result = fake_client.series("recording", start=0.0, end=300.0)
        result.points = []
        with patch.object(fake_client, "series", return_value=result):
            page.run()
            assert any("No samples match" in item.value for item in page.info)


def test_plot_contains_min_max_envelope(fake_client):
    points = fake_client.series("recording", start=0.0, end=300.0).points
    figure = chart(points, "gpu_util_pct", "GPU", "%")
    assert list(figure.data[0].y) == [5.0]
    assert list(figure.data[1].y) == [95.0]
    assert list(figure.data[2].y) == [50.0]
    assert figure.data[1].fill == "tonexty"


def test_reader_token_missing_or_rejected_is_not_disclosed(monkeypatch, tmp_path):
    token_file = tmp_path / "token"
    monkeypatch.setenv("LENS_READER_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("LENS_API_URL", "http://localhost:8000")
    with pytest.raises(DashboardError, match="credentials are missing"):
        TelemetryClient()
    token = "private_" * 6
    token_file.write_text(token)
    client = TelemetryClient()

    class Rejected:
        def open(self, request, **kwargs):
            raise HTTPError(request.full_url, 401, token, {}, None)

    monkeypatch.setattr(client_module, "build_opener", lambda *args: Rejected())
    with pytest.raises(DashboardError) as error:
        client.runs()
    assert token not in str(error.value)
    assert "rejected" in str(error.value)


def test_workspace_keeps_existing_recorded_explorer():
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard_app.py"))
    with patch("lens.dashboard.monitoring.render_monitoring") as render:
        page.run()
        assert not page.exception
        assert page.sidebar.radio[0].options == ["Monitoring", "Recorded experiments"]
        render.assert_called_once()
