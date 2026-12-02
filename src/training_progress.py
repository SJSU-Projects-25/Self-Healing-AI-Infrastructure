"""Opt-in completed-step recording using only the Python standard library."""

import atexit
import hashlib
import json
import re
import socket
import time
from contextlib import contextmanager
from pathlib import Path


class ProgressRecorder:
    def __init__(self, output_dir, *, job_id, session_id, rank, world_size,
                 device_index, synchronize, timing_method="cuda-synchronized-wall-v1", warmup_steps=5,
                 rolling=False):
        if not re.fullmatch(r"[\w.:-]{1,128}", session_id):
            raise ValueError("Supply a stable training session ID shared by all ranks")
        if not 0 <= rank < world_size <= 256 or warmup_steps < 0:
            raise ValueError("Invalid rank/world size or warmup count")
        self.metadata = {"job_id": str(job_id), "training_session_id": session_id,
                         "rank": rank, "node_id": socket.gethostname(),
                         "world_size": world_size, "cuda_device_index": device_index,
                         "timing_method": timing_method}
        self.synchronize = synchronize
        self.warmup_steps = warmup_steps
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"steps_{session_id}_rank_{rank}.jsonl"
        # Never append a restarted workload under already used step identities.
        if rolling:
            from lens.recording import SegmentedRecording
            self.handle = SegmentedRecording(self.path)
        else:
            self.handle = self.path.open("x", buffering=1)
        atexit.register(self.close)

    @contextmanager
    def step(self, sequence, items_processed):
        self.synchronize()
        started_at = time.time()
        started = time.perf_counter()
        yield
        self.synchronize()
        duration_ms = (time.perf_counter() - started) * 1000
        completed_at = time.time()
        quality = "warmup" if sequence <= self.warmup_steps else "valid"
        if completed_at < started_at or abs((completed_at - started_at) * 1000 - duration_ms) > 100:
            quality = "clock_adjusted"
        identity = [self.metadata["training_session_id"], self.metadata["rank"], sequence]
        event = {**self.metadata, "event_id": hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                 "step_sequence": sequence, "started_at": started_at, "completed_at": completed_at,
                 "duration_ms": duration_ms, "items_processed": items_processed, "quality": quality}
        self.handle.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")

    def close(self):
        self.handle.close()
