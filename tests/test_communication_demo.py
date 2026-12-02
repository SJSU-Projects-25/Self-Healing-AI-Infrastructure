import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "communication_demo", Path(__file__).parents[1] / "src/communication_demo.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def test_competitor_is_bounded_and_only_client_connects_to_allocated_master():
    args = demo.arguments([])
    server = demo.competitor_command(args, 0, "1234", "allocated-node")
    client = demo.competitor_command(args, 1, "1234", "allocated-node")
    assert client == server + ["allocated-node"]
    assert server[server.index("-D") + 1] == "90"
    assert server[server.index("--rate_limit") + 1] == "16"
    assert int(server[server.index("-p") + 1]) != 20000 + 1234 % 20000
    assert "--run_infinitely" not in server
    for argv in (
        ["--rate-gbps", "17"],
        ["--contention-seconds", "99999"],
        ["--baseline-seconds", "0"],
    ):
        with pytest.raises(SystemExit):
            demo.arguments(argv)
