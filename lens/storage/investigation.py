"""Quality-aware evidence from indexed samples, without guessing root causes."""

from collections import defaultdict

from sqlalchemy import Float, Integer, and_, case, cast, func, select

from lens.contracts.investigation import Investigation
from lens.storage.models import SampleRecord
from lens.storage.progress import summarize_progress
from lens.storage.queries import _filters, _run, _view_value, validate_window


def _step():
    table = SampleRecord.__table__
    return case(
        (
            and_(
                table.c.quality["ddp_step_time_ms"].astext.is_(None),
                table.c.step_time_observed_at.is_not(None),
                table.c.step_time_observed_at <= table.c.measured_at,
            ),
            table.c.ddp_step_time_ms,
        ),
        else_=None,
    )


def _rate(name):
    table = SampleRecord.__table__
    return case(
        (table.c.polling_interval_actual > 0, _view_value(name) / table.c.polling_interval_actual),
        else_=None,
    )


def peer_spread(points, expected_count, width):
    groups = defaultdict(list)
    for point in points:
        if point["gpu"] is not None and point["gpu_count"] >= 2:
            groups[point["timestamp"]].append(point)
    paired = [
        rows for rows in groups.values() if len(rows) == expected_count and expected_count >= 2
    ]
    peak = None
    divergent = 0
    for rows in paired:
        minimum = min(row["gpu"] for row in rows)
        maximum = max(row["gpu"] for row in rows)
        gap = maximum - minimum
        if peak is None or gap > peak["gap"]:
            peak = {"gap": gap, "timestamp": rows[0]["timestamp"]}
        if gap >= 25 and maximum >= 50:
            divergent += 1
    return {
        "max_pp": peak["gap"] if peak else None,
        "timestamp": peak["timestamp"] if peak else None,
        "paired_buckets": len(paired),
        "divergent_buckets": divergent,
        "threshold_pp": 25.0,
    }


def busiest_interval(points, expected_count, width, end):
    groups = defaultdict(list)
    for point in points:
        if point["gpu"] is not None and point["gpu_count"] >= 2:
            groups[point["timestamp"]].append(point)
    best, current = [], []
    for timestamp, rows in sorted(groups.items()):
        eligible = (
            len(rows) == expected_count and expected_count > 0 and all(r["gpu"] >= 80 for r in rows)
        )
        if not eligible:
            current = []
            continue
        if current and timestamp - current[-1] > width * 1.01:
            current = []
        current.append(timestamp)
        if len(current) > len(best):
            best = current.copy()
    return (
        {"start": best[0], "end": min(end, best[-1] + width), "buckets": len(best)}
        if len(best) >= 3
        else None
    )


def investigate(engine, cluster_id, run_id, *, start, end, node_id=None, gpu_index=None, bins=120):
    validate_window(start, end)
    table = SampleRecord.__table__
    gpu = _view_value("gpu_util_pct")
    memory = _view_value("gpu_mem_used_mb")
    capacity = case(
        (
            table.c.gpu_context["memory_quality"].astext.is_(None),
            cast(table.c.gpu_context["memory_total_mib"].astext, Float),
        ),
        else_=None,
    )
    memory_pct = case((capacity > 0, memory / capacity * 100), else_=None)
    model = table.c.gpu_context["model"].astext
    uuid = table.c.gpu_context["uuid"].astext
    packets = _rate("ib_port_xmit_packets_delta")
    wait = _rate("ib_port_xmit_wait_delta")
    step = _step()
    with engine.connect() as connection:
        run = _run(connection, cluster_id, run_id)
        expected = [
            s
            for s in run["expected_sources"]
            if (node_id is None or node_id == s["node_id"])
            and (gpu_index is None or gpu_index == s["gpu_index"])
        ]
        # Bound the whole response, including jobs with many GPU channels.
        bucket_count = min(bins, max(1, 2000 // max(1, len(expected))))
        width = max(1.0, (end - start) / bucket_count)
        bucket = cast(func.floor((table.c.measured_at - start) / width), Integer)
        filters = _filters(run, start, end, node_id, gpu_index, run["last_ingest_order"])
        summaries = (
            connection.execute(
                select(
                    table.c.node_id,
                    table.c.gpu_index,
                    func.count().label("samples"),
                    func.min(table.c.measured_at).label("first_at"),
                    func.max(table.c.measured_at).label("last_at"),
                    func.count(gpu).label("gpu_count"),
                    func.avg(gpu).label("gpu_mean"),
                    func.percentile_cont(0.95).within_group(gpu).label("gpu_p95"),
                    func.max(gpu).label("gpu_max"),
                    func.count(case((gpu < 10, 1))).label("low_count"),
                    func.count(case((gpu >= 80, 1))).label("busy_count"),
                    func.max(memory).label("memory_peak_mib"),
                    func.array_agg(func.distinct(model))
                    .filter(model.is_not(None))
                    .label("gpu_models"),
                    func.array_agg(func.distinct(uuid))
                    .filter(uuid.is_not(None))
                    .label("gpu_uuids"),
                    func.count(capacity).label("capacity_count"),
                    func.min(capacity).label("capacity_min_mib"),
                    func.max(capacity).label("capacity_max_mib"),
                    func.count(memory_pct).label("memory_pct_count"),
                    func.max(memory_pct).label("memory_peak_pct"),
                    func.count(packets).label("packets_count"),
                    func.avg(packets).label("packets_mean"),
                    func.max(packets).label("packets_peak"),
                    func.count(wait).label("wait_count"),
                    func.avg(wait).label("wait_mean"),
                    func.max(wait).label("wait_peak"),
                    func.count(step).label("step_count"),
                    func.percentile_cont(0.95).within_group(step).label("step_p95"),
                    func.sum(_view_value("ib_port_xmit_discards_delta")).label("discards"),
                    func.sum(_view_value("ib_sq_num_to_delta")).label("timeouts"),
                )
                .where(*filters)
                .group_by(table.c.node_id, table.c.gpu_index)
                .order_by(table.c.node_id, table.c.gpu_index)
            )
            .mappings()
            .all()
        )
        grouped = (
            connection.execute(
                select(
                    bucket.label("bucket"),
                    table.c.node_id,
                    table.c.gpu_index,
                    func.count().label("samples"),
                    func.count(gpu).label("gpu_count"),
                    func.avg(gpu).label("gpu"),
                    func.min(gpu).label("gpu_min"),
                    func.max(gpu).label("gpu_max"),
                    func.avg(memory).label("memory"),
                    func.avg(packets).label("packets"),
                    func.avg(wait).label("wait"),
                    func.avg(step).label("step"),
                )
                .where(*filters)
                .group_by(bucket, table.c.node_id, table.c.gpu_index)
                .order_by(bucket, table.c.node_id, table.c.gpu_index)
            )
            .mappings()
            .all()
        )
        training = (
            summarize_progress(connection, run, start=start, end=end, node_id=node_id, bins=bins)
            if gpu_index is None
            else None
        )
    sources = [
        {
            **dict(row),
            "gpu_models": sorted(row["gpu_models"] or []),
            "gpu_uuids": sorted(row["gpu_uuids"] or []),
        }
        for row in summaries
    ]
    points = [
        {
            **{k: v for k, v in row.items() if k != "bucket"},
            "timestamp": start + row["bucket"] * width,
        }
        for row in grouped
    ]
    spread = peer_spread(points, len(expected), width)
    busy_interval = busiest_interval(points, len(expected), width, end)
    samples = sum(s["samples"] for s in sources)
    gpu_count = sum(s["gpu_count"] for s in sources)
    low_count = sum(s["low_count"] for s in sources)
    busy_count = sum(s["busy_count"] for s in sources)
    step_count = sum(s["step_count"] for s in sources)
    network_count = sum(s["packets_count"] for s in sources)
    low_pct = low_count / gpu_count * 100 if gpu_count else None
    findings = []
    if spread["divergent_buckets"]:
        findings.append(
            {
                "id": "peer-spread",
                "kind": "observation",
                "title": "A peer activity gap was observed",
                "detail": f"{spread['divergent_buckets']} of {spread['paired_buckets']} paired buckets crossed the inspection threshold; the largest spread was {spread['max_pp']:.1f} pp. This does not establish a slow rank.",
                "evidence": [
                    f"{spread['divergent_buckets']} paired buckets had a spread ≥25 pp while one GPU was ≥50% active.",
                    "Each compared GPU contributed at least two valid measurements per bucket.",
                ],
                "next_steps": [
                    "Zoom into the highlighted interval and compare GPU activity with port counters.",
                    "Check per-rank step and collective durations before assigning a straggler.",
                    "Inspect input loading, rank placement and scheduler events for the same interval.",
                ],
                "start": max(start, spread["timestamp"] - 5),
                "end": min(end, spread["timestamp"] + width + 5),
            }
        )
    if low_pct is not None and low_pct >= 20:
        findings.append(
            {
                "id": "low-activity",
                "kind": "observation",
                "title": "Low activity occupies part of this capture",
                "detail": f"{low_pct:.1f}% of valid GPU observations were below 10% activity. Startup, shutdown and normal synchronization may contribute.",
                "evidence": [
                    f"{low_count:,} of {gpu_count:,} valid GPU observations were below the 10% inspection threshold.",
                    "This is a sample fraction, not measured wasted time or model efficiency.",
                ],
                "next_steps": [
                    "Narrow the timeline to the steady training region before judging capacity.",
                    "Compare the same interval across peers. A shared drop and a single-node drop need different investigations.",
                    "Use completed-step and input-pipeline timings to distinguish waiting from planned inactivity.",
                ],
            }
        )
        if busy_interval:
            item = findings.pop()
            item.update(
                title="The average hides a busier interval",
                detail="Every selected GPU reached ≥80% activity in consecutive aligned buckets. The capture-wide average also includes quieter periods; inspect the busier interval before judging capacity.",
                start=busy_interval["start"],
                end=busy_interval["end"],
            )
            item["evidence"].append(
                f"{busy_interval['buckets']} consecutive buckets had ≥80% mean activity on every selected GPU, with at least two valid readings each."
            )
            findings.insert(0, item)
    if samples and not (training and training["valid_count"]):
        findings.append(
            {
                "id": "step-gap",
                "kind": "measurement_gap",
                "title": "Training slowdown cannot yet be measured",
                "detail": "No eligible distinct completed-step events are available in this window. Network activity alone cannot establish training impact.",
                "evidence": [
                    f"{training['event_count'] if training else 0:,} distinct step events available in this scope; warmup and clock-adjusted events are excluded.",
                    "Per-poll step readings are not counted as distinct completed steps.",
                    "Rank device indices are CUDA-local; they cannot be mapped to a physical GPU filter without device identity.",
                ],
                "next_steps": [
                    "Instrument completed training steps per rank using their actual completion timestamps.",
                    "Add collective durations to separate communication waits from compute and input loading.",
                ],
            }
        )
    if samples and not findings:
        findings.append(
            {
                "id": "no-rule-hit",
                "kind": "observation",
                "title": "No configured observation threshold was crossed",
                "detail": "The selected signals did not trigger these inspection rules. This does not establish workload health or efficiency.",
                "evidence": [
                    "These activity/spread rules are independent of saved-model classifications; incident alerts are not enabled."
                ],
                "next_steps": [
                    "Inspect the per-node timeline and verify instrumentation coverage before drawing a conclusion."
                ],
            }
        )
    observed = {(s["node_id"], s["gpu_index"]) for s in sources}
    return Investigation(
        run_id=run_id,
        start=start,
        end=end,
        snapshot=run["last_ingest_order"],
        bucket_seconds=width,
        samples=samples,
        gpu_count=gpu_count,
        gpu_mean=sum(s["gpu_mean"] * s["gpu_count"] for s in sources if s["gpu_count"]) / gpu_count
        if gpu_count
        else None,
        low_pct=low_pct,
        busy_pct=busy_count / gpu_count * 100 if gpu_count else None,
        step_count=step_count,
        network_count=network_count,
        sources=sources,
        points=points,
        findings=findings,
        missing_sources=[
            f"{s['node_id']} / GPU {s['gpu_index']}"
            for s in expected
            if (s["node_id"], s["gpu_index"]) not in observed
        ],
        peer_spread=spread,
        training=training,
    )
