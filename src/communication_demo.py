#!/usr/bin/env python3
"""Finite distributed-training demo with a bounded, allocation-local RDMA competitor."""

import argparse
import json
import os
import signal
import subprocess
import time
from datetime import timedelta
from pathlib import Path


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-seconds", type=int, default=90)
    parser.add_argument("--contention-seconds", type=int, default=90)
    parser.add_argument("--recovery-seconds", type=int, default=90)
    parser.add_argument("--rate-gbps", type=int, default=16)
    args = parser.parse_args(argv)
    if not (
        60 <= args.baseline_seconds <= 180
        and 30 <= args.contention_seconds <= 120
        and 60 <= args.recovery_seconds <= 180
        and 1 <= args.rate_gbps <= 16
    ):
        parser.error("Use 60–180s baseline/recovery, 30–120s contention and 1–16 Gbps")
    return args


def competitor_command(args, rank, job_id, master):
    command = [
        "ib_write_bw",
        "-d",
        "mlx4_0",
        "-i",
        "1",
        "-b",
        "-D",
        str(args.contention_seconds),
        "-p",
        str(40000 + int(job_id) % 10000),
        "--rate_limit",
        str(args.rate_gbps),
        "--rate_units",
        "g",
        "--rate_limit_type",
        "SW",
    ]
    if rank == 1:
        command.append(master)
    return command


def stop(*_):
    raise SystemExit(143)


def main(argv=None):
    args = arguments(argv)
    signal.signal(signal.SIGTERM, stop)
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from training_progress import ProgressRecorder

    if int(os.environ.get("SLURM_NTASKS", "0")) != 2:
        raise ValueError("Run through start_monitoring.sh with exactly two allocated nodes")
    rank = int(os.environ["SLURM_PROCID"])
    master = os.environ["MASTER_ADDR"]
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_NODELIST"]], text=True
    ).splitlines()
    if len(nodes) != 2 or master != nodes[0] or rank not in (0, 1):
        raise ValueError("RDMA peer must be the first node in this two-node allocation")
    if int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) < 2:
        raise ValueError("Allocate two CPU cores per task for training and the competitor")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=60))
    model = DistributedDataParallel(torch.nn.Linear(4096, 4096, bias=False).cuda(), device_ids=[0])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    inputs = torch.randn(32, 4096, device="cuda")
    root = Path(os.environ["LENS_PROGRESS_DIR"])
    recorder = ProgressRecorder(
        root,
        job_id=os.environ["SLURM_JOB_ID"],
        session_id=os.environ["LENS_TRAINING_SESSION_ID"],
        rank=rank,
        world_size=2,
        device_index=0,
        synchronize=torch.cuda.synchronize,
        rolling=os.environ.get("LENS_ROLLING_RECORDINGS") == "1",
    )
    competitor = None
    stress_log = None
    launched = False
    phase = None
    dist.barrier()
    started = time.monotonic()
    duration = args.baseline_seconds + args.contention_seconds + args.recovery_seconds
    marker = (root / f"demo_phases_rank_{rank}.jsonl").open("x", buffering=1)
    try:
        step = 0
        while time.monotonic() - started < duration:
            elapsed = time.monotonic() - started
            current = (
                "baseline"
                if elapsed < args.baseline_seconds
                else "contention"
                if elapsed < args.baseline_seconds + args.contention_seconds
                else "recovery"
            )
            if current != phase:
                phase = current
                record = dict(
                    timestamp=time.time(),
                    phase=phase,
                    rank=rank,
                    kind="controlled-network-competitor",
                    rate_gbps=args.rate_gbps,
                )
                marker.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if not launched and elapsed >= args.baseline_seconds + (2 if rank else 0):
                stress_log = (root / f"rdma_demo_rank_{rank}.log").open("x")
                competitor = subprocess.Popen(
                    competitor_command(args, rank, os.environ["SLURM_JOB_ID"], master),
                    stdout=stress_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                launched = True
            if competitor is not None and competitor.poll() is not None and competitor.returncode:
                raise RuntimeError(f"RDMA competitor failed with exit {competitor.returncode}")
            # Include real gradient communication and optimizer work in completed-step timing.
            step += 1
            with recorder.step(step, 32):
                optimizer.zero_grad(set_to_none=True)
                model(inputs).square().mean().backward()
                optimizer.step()
            if step % 500 == 0:
                print(f"rank={rank} step={step} phase={phase}", flush=True)
        if not launched or competitor.poll() != 0:
            raise RuntimeError("RDMA competitor did not complete successfully")
    finally:
        if competitor is not None and competitor.poll() is None:
            os.killpg(competitor.pid, signal.SIGTERM)
            try:
                competitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(competitor.pid, signal.SIGKILL)
                competitor.wait()
        if stress_log:
            stress_log.close()
        marker.close()
        recorder.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
