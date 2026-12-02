"""Run selection, freshness and bounded telemetry charts."""

from datetime import UTC, datetime
from html import escape
from math import floor

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lens.dashboard.client import DashboardError, TelemetryClient

COLORS = ["#0f766e", "#2563eb", "#b45309", "#7c3aed", "#be185d", "#475569"]
METRICS = [
    ("gpu_util_pct", "GPU utilization", "%"),
    ("gpu_mem_used_mb", "GPU memory", "MiB"),
    ("ib_port_xmit_wait_delta", "InfiniBand transmit wait", "counter delta / poll"),
    ("ddp_step_time_ms", "Training step duration", "ms"),
    ("ib_port_xmit_data_delta", "InfiniBand transmit data", "counter delta / poll"),
]
STATUS = {
    "fresh": "Receiving recent measurements",
    "stale": "Measurements are stale",
    "missing": "Expected source has no measurements",
    "replay": "Recorded telemetry",
    "clock_skew": "Measurement clock is ahead of the server",
}


def utc(value):
    return datetime.fromtimestamp(value, UTC).strftime("%Y-%m-%d %H:%M:%S UTC") if value else "—"


def number(value, suffix=""):
    return "—" if value is None else f"{value:,.1f}{suffix}"


def chart(points, metric, title, unit):
    figure = go.Figure()
    sources = sorted({(point.node_id, point.gpu_index) for point in points})
    # IB counters describe a node/port. Multi-GPU traces stay separate; never sum them.
    for index, (node, gpu) in enumerate(sources):
        selected = [p for p in points if (p.node_id, p.gpu_index) == (node, gpu)]
        times = [datetime.fromtimestamp(p.timestamp, UTC) for p in selected]
        stats = [p.metrics[metric] for p in selected]
        color = COLORS[index % len(COLORS)]
        name = f"{node} · GPU {gpu}" if gpu >= 0 else f"{node} · GPU unknown"
        figure.add_trace(
            go.Scatter(
                x=times,
                y=[p.min for p in stats],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
                legendgroup=name,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=times,
                y=[p.max for p in stats],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=_rgba(color, 0.13),
                showlegend=False,
                hoverinfo="skip",
                legendgroup=name,
            )
        )
        figure.add_trace(
            go.Scatter(
                x=times,
                y=[p.mean for p in stats],
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2},
                marker={"size": 3},
                connectgaps=False,
                customdata=[[p.min, p.max, p.count] for p in stats],
                legendgroup=name,
                hovertemplate=(
                    "%{x|%H:%M:%S} UTC<br>Mean: %{y:.2f}<br>"
                    "Range: %{customdata[0]:.2f} – %{customdata[1]:.2f}"
                    "<br>Valid measurements: %{customdata[2]}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure.update_layout(
        title={"text": title, "font": {"size": 17}},
        height=280,
        margin={"l": 25, "r": 15, "t": 45, "b": 20},
        template="plotly_white",
        xaxis_title="Time (UTC)",
        yaxis_title=unit,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.3},
    )
    return figure


def _rgba(color, alpha):
    return "rgba(" + ",".join(str(int(color[i : i + 2], 16)) for i in (1, 3, 5)) + f",{alpha})"


def render_monitoring():
    st.markdown(
        """
    <div style="background:#102f3a;color:#fff;padding:26px 30px;border-radius:14px;margin-bottom:24px">
      <div style="color:#83d7cb;font-size:12px;letter-spacing:2px">LENS / CLUSTER OBSERVABILITY</div>
      <h1 style="color:#fff;font-size:30px;margin:5px 0">Training telemetry</h1>
      <div style="color:#c6dce1">Trace GPU activity, network pressure and training performance.</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    try:
        client = TelemetryClient()
        _run_picker(client)
    except DashboardError as error:
        st.error(str(error))
        st.button("Retry connection")


def _run_picker(client):
    cursors = st.session_state.setdefault("run_page_cursors", [None])
    page = client.runs(cursor=cursors[-1])
    if not page.items:
        st.info("No runs received yet. Send a telemetry batch to begin monitoring.")
        st.button("Refresh runs")
        return
    labels = {
        run.run_id: f"{run.run_id} · {'Recorded' if run.mode == 'replay' else 'Live'}"
        for run in page.items
    }
    selected = st.selectbox("Training run", list(labels), format_func=labels.get)
    previous, following, refresh, _ = st.columns([1, 1, 1, 4])
    if previous.button("Newer runs", disabled=len(cursors) == 1):
        cursors.pop()
        st.rerun()
    if following.button("Older runs", disabled=page.next_cursor is None):
        cursors.append(page.next_cursor)
        st.rerun()
    refresh.button("Refresh runs")
    run = next(run for run in page.items if run.run_id == selected)
    nodes = sorted({source.node_id for source in run.sources})
    controls = st.columns([2, 1, 2, 1])
    node = controls[0].selectbox("Node", [None, *nodes], format_func=lambda x: x or "All nodes")
    gpus = sorted({s.gpu_index for s in run.sources if node is None or s.node_id == node})
    gpu = controls[1].selectbox(
        "GPU", [None, *gpus], format_func=lambda x: "All GPUs" if x is None else str(x)
    )
    window = controls[2].selectbox(
        "Time window",
        [60, 300, 900, 3600, 21600, 86400],
        index=1,
        format_func=lambda x: f"{x // 60:,} minutes",
    )
    auto = controls[3].toggle("Auto refresh", value=False, help="Refresh every five seconds.")
    anchor = st.radio(
        "Window position", ["Latest measurements", "Choose end time"], horizontal=True
    )
    selected_end = None
    if anchor == "Choose end time":
        # Include the final sample in the API's half-open window, retaining seconds.
        initial = datetime.fromtimestamp(
            floor(run.last_measurement_at or page.server_time) + 1, UTC
        )
        date, clock = st.columns(2)
        day = date.date_input("End date (UTC)", value=initial.date())
        value = clock.time_input("End time (UTC)", value=initial.time(), step=1)
        selected_end = datetime.combine(day, value, UTC).timestamp()

    @st.fragment(run_every=5 if auto else None)
    def display():
        try:
            _render_run(client, selected, node, gpu, window, selected_end)
        except DashboardError as error:
            st.error(str(error))

    display()


def _render_run(client, run_id, node, gpu, window, selected_end):
    detail = client.run(run_id)
    run = detail.run
    badge = "RECORDED RUN" if run.mode == "replay" else "LIVE RUN"
    st.markdown(f"**{badge}** · Cluster {escape(run.cluster_id)} · Job {escape(run.job_id)}")
    status = STATUS[run.data_status]
    if run.data_status == "fresh":
        st.success(status)
    elif run.data_status == "replay":
        st.info("Recorded telemetry. Measurements retain their original timestamps.")
    else:
        st.warning(status + ". Check the source details below.")
    st.caption(
        f"Last measurement: {utc(run.last_measurement_at)}  ·  Last batch received: {utc(run.last_received_at)}"
    )
    if run.last_measurement_at is None:
        st.info("This run has no measurements yet.")
        return
    # Stale live runs use server time so an outage does not masquerade as a current chart.
    end = selected_end
    if end is None:
        end = (run.last_measurement_at + 0.001) if run.mode == "replay" else detail.server_time
    if end <= 0:
        st.warning("Choose an end time after the Unix epoch.")
        return
    start = max(0.0, end - window)
    series = client.series(
        run_id, start=start, end=end, node_id=node, gpu_index=gpu, max_points=600
    )
    stats = series.stats
    cards = st.columns(4)
    cards[0].metric("Samples in window", f"{stats.sample_count:,}")
    cards[1].metric("Average GPU utilization", number(stats.metrics["gpu_util_pct"].mean, "%"))
    cards[2].metric(
        "P95 step duration",
        number(stats.step_p95_ms, " ms"),
        help="P95 across telemetry observations. Repeated readings of a completed step are included.",
    )
    cards[3].metric("Flagged samples", f"{stats.flagged_sample_count:,}")
    st.caption(
        f"{utc(start)} → {utc(end)} · {run.sample_count:,} samples / {run.batch_count:,} batches in this run"
    )
    if not series.points:
        st.info("No samples match this time window and source selection.")
    else:
        if stats.legacy_step_alignment_count:
            st.warning(
                "This recording contains step timings with unknown causal alignment. Use them for historical exploration only."
            )
        st.caption(
            "Lines show bucket means; shaded ranges preserve minima and maxima. Statistics use all valid measurements in the window."
        )
        left, right = st.columns(2)
        for index, (metric, title, unit) in enumerate(METRICS):
            if stats.metrics[metric].count == 0:
                continue
            with left if index % 2 == 0 else right:
                st.plotly_chart(
                    chart(series.points, metric, title, unit),
                    width="stretch",
                    key=f"chart_{metric}",
                )
        st.caption(
            "IB counters are shown as deltas per poll, without conversion to bytes or summing across GPUs. Flagged metric values are excluded except the historical step timings noted above."
        )
    with st.expander(
        "Source freshness and data quality",
        expanded=run.data_status in ("missing", "stale", "clock_skew"),
    ):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Node": source.node_id,
                        "GPU": source.gpu_index,
                        "Samples": source.sample_count,
                        "Last measurement (UTC)": utc(source.last_measurement_at),
                        "Status": STATUS[source.data_status],
                    }
                    for source in run.sources
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Live sources become stale after 15 seconds without a measurement. Freshness describes data delivery, not model health."
        )
        st.write(
            f"{stats.flagged_sample_count:,} samples have quality flags; {stats.legacy_step_alignment_count:,} have uncertain legacy step alignment in the selected window."
        )
