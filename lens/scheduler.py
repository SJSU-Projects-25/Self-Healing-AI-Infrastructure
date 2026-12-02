"""Read and normalize ordinary-account Slurm reports without querying other nodes."""

import math
import re
import subprocess
import tempfile
import uuid

from lens.contracts.scheduler import SchedulerSnapshot
from lens.contracts.telemetry import parse_json_object

OFFLINE = {"DOWN", "NOT_RESPONDING", "UNKNOWN"}
MAX_OUTPUT = 8 * 1024 * 1024


def number(value):
    if isinstance(value, dict):
        value = value.get("number") if value.get("set") and not value.get("infinite") else None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    return (
        None
        if value in (4294967294, 4294967295, 18446744073709551614, 18446744073709551615)
        else value
    )


def tres(text, name):
    found = re.search(r"(?:^|,)" + re.escape(name) + r"=(\d+)(?:,|$)", text or "")
    return int(found[1]) if found else None


def normalize(raw, *, cluster_id, observed_at, hostname_suffix=None, queue=None):
    if raw.get("errors") or raw.get("warnings") or not raw.get("nodes"):
        raise ValueError("Incomplete scheduler report")
    nodes = []
    for source in raw["nodes"]:
        aliases = {source["name"], source.get("hostname") or source["name"]}
        if hostname_suffix:
            aliases.update(f"{name}.{hostname_suffix}" for name in list(aliases) if "." not in name)
        states = source.get("state") or ["UNKNOWN"]
        load, free = number(source.get("cpu_load")), number(source.get("free_mem"))
        if OFFLINE.intersection(states):
            load = free = None
        configured = tres(source.get("tres"), "gres/gpu")
        if configured is None and source.get("tres"):
            configured = 0
        allocated = tres(source.get("tres_used"), "gres/gpu")
        if allocated is None:
            counts = re.findall(
                r"(?:^|,)gpu(?::[^:,()]+)?:(\d+)(?=\(|,|$)", source.get("gres_used") or ""
            )
            allocated = sum(map(int, counts)) if counts else (0 if configured == 0 else None)
        nodes.append(
            dict(
                node_id=source["name"],
                aliases=sorted(aliases),
                partitions=source.get("partitions") or [],
                states=states,
                gpu_resources=source.get("gres") or None,
                configured_gpus=configured,
                allocated_gpus=allocated,
                configured_cpus=number(source.get("cpus")),
                allocated_cpus=number(source.get("alloc_cpus")),
                scheduler_memory_mb=number(source.get("real_memory")),
                reserved_memory_mb=number(source.get("alloc_memory")),
                reported_cpu_load=load / 100 if load is not None else None,
                reported_free_memory_mb=free,
                boot_at=number(source.get("boot_time")),
                reason=source.get("reason") or None,
            )
        )
    jobs, pending = None, None
    if queue is not None:
        jobs, pending = {}, {}
        for line in queue.splitlines():
            if not line.strip():
                continue
            state, reason = line.split("|", 1)
            state, reason = state.strip(), reason.strip().strip("()")[:128]
            jobs[state] = jobs.get(state, 0) + 1
            if state == "PENDING":
                reason = reason if reason in pending or len(pending) < 63 else "Other"
                pending[reason] = pending.get(reason, 0) + 1
    return SchedulerSnapshot.model_validate(
        dict(
            cluster_id=cluster_id,
            snapshot_id=uuid.uuid4().hex,
            observed_at=observed_at,
            controller_updated_at=number(raw.get("last_update")),
            nodes=nodes,
            jobs=jobs,
            pending_reasons=pending,
        )
    )


def command_output(command):
    with tempfile.TemporaryFile() as output:
        subprocess.run(command, stdout=output, stderr=subprocess.DEVNULL, check=True, timeout=20)
        if output.tell() > MAX_OUTPUT:
            raise ValueError("Scheduler report exceeds size limit")
        output.seek(0)
        return output.read()


def collect(*, cluster_id, observed_at, hostname_suffix=None):
    raw = parse_json_object(command_output(["scontrol", "--json", "show", "nodes"]))
    try:
        queue = command_output(["squeue", "--noheader", "--format=%T|%R"]).decode()
    except (OSError, subprocess.SubprocessError, ValueError):
        queue = None
    return normalize(
        raw,
        cluster_id=cluster_id,
        observed_at=observed_at,
        hostname_suffix=hostname_suffix,
        queue=queue,
    )
