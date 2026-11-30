from lens.storage.investigation import busiest_interval, peer_spread


def point(time, node, value, count=2):
    return {
        "timestamp": float(time),
        "node_id": node,
        "gpu_index": 0,
        "gpu": value,
        "gpu_count": count,
    }


def test_busy_interval_requires_every_peer_and_does_not_bridge_missing_buckets():
    points = [point(time, node, 95.0) for time in (1, 2, 3, 6, 7) for node in ("g1", "g2")]
    assert busiest_interval(points, 2, 1.0, 10.0) == {"start": 1.0, "end": 4.0, "buckets": 3}
    points[3]["gpu"] = None
    assert busiest_interval(points, 2, 1.0, 10.0) is None


def test_peer_comparison_requires_two_valid_samples_for_every_selected_source():
    points = [
        point(1, "g1", 100.0),
        point(1, "g2", 0.0, 1),
        point(2, "g1", 80.0),
        point(2, "g2", 40.0),
    ]
    result = peer_spread(points, 2, 1.0)
    assert result["max_pp"] == 40.0 and result["paired_buckets"] == 1
    assert peer_spread(points, 3, 1.0)["max_pp"] is None
