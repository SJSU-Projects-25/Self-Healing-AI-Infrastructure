# HPC to laptop demo

This workflow runs the existing synthetic DDP workload and standard-library poller on two allocated P100 nodes, produces five-second JSON batches on the login node, forwards them over HTTPS, and charts the committed data locally. It requires no AWS resources or GPU-worker internet access. It demonstrates raw telemetry delivery, including measured GPU activity and IB counters; it does not demonstrate validated contention detection or incident alerts.

```text
Two Slurm GPU nodes: training + CSV poller
  -> shared per-run directory
  -> finite login-node batcher + publisher
  -> Cloudflare Quick Tunnel HTTPS
  -> local FastAPI -> PostgreSQL -> local React console / Streamlit
```

## Verified branch state

On November 30, `origin/add-label-data-dashboard` was an ancestor of `origin/main`, 16 commits behind and zero ahead. Madhu's `2b6e5d6` and `cd7501b` live-script changes were already in main. Saim's `eb9d4be` retrained artifacts were also in main. No fetched branch contained `ddp_comm_workload_instrumented.py`. The current account could not read Madhu's private `/home/018291533/lens_poc` directory. The demo therefore uses the existing `src/ddp_workload.py`, without fabricating a replacement for the missing workload or injecting IB stress.

## Start local services and the tunnel

Follow [monitoring setup](monitoring.md) for database secrets and the separate publisher/reader credentials. Start Docker and run:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion --profile dashboard --profile console up -d --wait dashboard console
docker compose -p lens-local-ingestion -f compose.yaml -f compose.demo.yaml up -d --no-deps tunnel
docker compose -p lens-local-ingestion -f compose.yaml -f compose.demo.yaml logs tunnel
```

The tunnel logs contain a `https://…trycloudflare.com` URL. Its `/health/ready` path should return 200 from the login node. The publisher endpoint is that URL plus `/api/v1/batches`. This explicitly exposes the API through Cloudflare, which relays its telemetry and authentication headers. The database and Streamlit UI remain local. API reads and writes still require their separate bearer credentials; health and API documentation routes are public. Keep the laptop awake and Docker/tunnel running during the demo.

[Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) require no account, are temporary, change hostname when recreated, and have no uptime guarantee. The demo uses HTTP/2 to the tunnel edge, normal certificate verification, and a pinned official container digest. An ngrok HTTPS endpoint can be supplied instead; the publisher sends a non-browser user agent and warning-skip header. It never follows redirects carrying credentials.

Stop public exposure afterward:

```bash
docker compose -p lens-local-ingestion -f compose.yaml -f compose.demo.yaml stop tunnel
```

Do not use `--remove-orphans` in another Compose command while relying on the tunnel.

## Files and runtime on HPC

Use your own private demo directory, referred to as `$DEMO_ROOT` below. Upload these source files, preserving their relative paths:

- `lens/__init__.py`, `lens/contracts/`, `lens/replay.py`, `lens/collection.py`, `lens/progress_collection.py`, `lens/publisher.py`;
- `src/telemetry_poller.py`, `src/ddp_workload.py`, and `src/training_progress.py`;
- `scripts/start_hpc_demo.sh`, `scripts/submit_hpc_demo.sh`, `scripts/run_hpc_demo_node.sh`, `scripts/run_demo_gateway.py`.

The login-side Python must be 3.11 with Pydantic 2. The verified site environment was `/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate`, providing Python 3.11.13, Pydantic 2.10.6, and PyTorch 2.6.0+cu124. Workers run only the existing collector and PyTorch workload. No worker package installation or network changes are required.

Create a dedicated publisher credential using `lens-admin create-publisher`, then transfer its token privately over SSH to `$DEMO_ROOT/publisher_token`, mode `0600`. Do not paste tokens into shell history, source files, or chat. Save the current HTTPS batch endpoint in `$DEMO_ROOT/demo_endpoint`; this URL is not the token. The currently prepared host/path/credential ID are recorded locally in ignored `secrets/hpc_demo.json`, with the endpoint also in `secrets/demo_endpoint`.

The short runner uses `/tmp/lens-demo-<uid>-<jobid>` for SQLite state because this cluster's home directory is NFS. Never place active SQLite state or lock files on NFS. Keep that local state and the shared raw/batch files for retries. This demo is not a guarantee of state recovery after login-node replacement or `/tmp` cleanup; preserve/restore closed state databases when extending it into a persistent publisher. Confirm site policy before operating a long-running gateway service. This runner is finite and exits after the allocation completes or its deadline expires.

## Run again

In the HPC login shell:

```bash
bash "$DEMO_ROOT/scripts/start_hpc_demo.sh"
# Or pass a replacement HTTPS batch URL as its first argument.
```

The script requests two P100 GPUs for at most three minutes, with 8 GiB memory and two CPUs per node. It does not pin a node list. It collects an idle period, runs a bounded synthetic training phase, then records the return to idle. GPU scheduling may delay startup. Ctrl-C stops the foreground gateway; use `scancel JOB_ID` separately to release an unwanted allocation. Check `squeue -u "$USER"` and `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`.

After uploading the updated sources and migrating/restarting the local API, the current wrapper selects `telemetry-v2` for new jobs. It carries capacity and newly recorded model/UUID through to the [React console](console.md) at <http://127.0.0.1:3000>. `LENS_DEMO_SCHEMA=telemetry-v1` selects the older format when required. Direct batcher/gateway CLI defaults remain v1. Do not change schema while resuming a job's existing SQLite state. Previously uploaded HPC directories retain their old code until explicitly updated.

Open <http://127.0.0.1:8501>, refresh the run list, select `hpc-demo-JOB_ID`, and enable **Auto refresh**. GPU/memory/network charts should update. The existing workload reports running-average step timing rather than timestamped completed steps, so the new batcher leaves step observations unavailable. It never turns that running average into an instantaneous causal step metric. Original IB counter units are preserved; activity on a port is not proof of contention or exclusive job attribution.

After collection ends, **stale** is expected. To inspect the completed recording later, choose **Window position → Choose end time**, whose initial value uses the run's last measurement, or select a wider time window. This slice has no completed-job lifecycle state in the API.

## Batching and delivery behavior

`python -m lens.collection` / `lens-batch` incrementally reads complete newline-terminated CSV records, persists offsets and source/session identities with samples, and creates validated `telemetry-v1` batches without loading a model. A durable SQLite outbox precedes atomic publication of closed `batch_*.json` files. Missing sources are explicit; late observations produce another uniquely sequenced batch for their original window. Restart resumes the same identities. Truncation or changed prefix/cursor data stops collection rather than silently reusing progress. Input files must remain append-only poller-format CSVs; quoted multiline records and arbitrary edits to earlier contents are unsupported. The source-file import session is assigned by this adapter, not a claim that the original poller recorded its process identity.

Add `--schema-version telemetry-v2` to preserve device context. To inspect capacity already present in a completed source CSV without allocating GPUs again, use a separate replay run/state/output:

```bash
uv run --locked lens-batch --run-dir /path/to/completed/csvs \
  --output-dir spool/capacity-replay/batches --state spool/capacity-replay/producer.db \
  --cluster-id sjsu --run-id capacity-replay-JOB_ID --job-id JOB_ID \
  --source NODE_A:0 --source NODE_B:0 --mode replay --schema-version telemetry-v2 --once
uv run --locked lens-publish --input spool/capacity-replay/batches \
  --endpoint http://127.0.0.1:8000/api/v1/batches --token-file secrets/publisher_token \
  --state spool/capacity-replay/publisher.db --once
```

Run these on the laptop with a private publisher credential scoped to the supplied cluster. Use the actual job/source values and a distinct run ID. Do not reuse the original live capture's identity for enriched historical observations.

`--once` reads a completed source and flushes its remaining rows, including the final partial time window. Do not use it while the source is still writing. Source completion markers are written only after the node wrapper closes its collector. Empty windows produce no batch; if every row was already published, an additional empty lifecycle/final event is not synthesized. The native batcher uses a conservative 256 MiB state/spool budget; the finite gateway demo's small allocation bounds its input volume.

`python -m lens.publisher` / `lens-publish` reads completed files, POSTs their validated content, verifies the durable receipt's full identity/hash/status, and only then commits its local acknowledgement ledger. A lost reply can safely cause a duplicate POST. Authentication/conflict errors stop delivery; network/429/server errors retain inputs and retry with capped backoff. No input file is deleted. A local process lock prevents two publishers sharing one ledger. The ledger is scoped to the endpoint, so a changed tunnel URL resends safely and relies on server deduplication. Failed files are retained for inspection; automatic quarantine, fair scheduling across runs, archive retention, and production disk management remain package 8 work.

Legacy `health-v1` batches can be forwarded with explicit cluster/job/GPU flags only after their writer stops (`--once`). They retain replay mode and historical alignment warnings. Watching Madhu's non-atomic legacy JSON outputs directly is deliberately unsupported. Use the new batcher for live delivery.

## Completed-step recording

The updated demo explicitly enables synchronized per-rank progress. Migrate/restart the API at `0004_training_progress` before uploading these sources or launching the new wrapper. The submission script supplies one shared `LENS_TRAINING_SESSION_ID` to all ranks. The workload writes `steps_<session>_rank_<rank>.jsonl` beside the CSV files; the gateway forwards progress batches from a separate `progress_batches/` directory using its own local `progress.db` journal and the existing publisher receipt ledger. It also continues forwarding telemetry-v2 batches. Previously uploaded demo directories keep their previous behavior.

For a separate workload, opt in with `--progress-dir` and a new `--training-session-id` on the checked-in DDP workload, or use the standard-library `ProgressRecorder` around completed iterations in your workload. All ranks must use the same new session ID, correct rank/world size and declared node placement. Existing regular workload invocations remain uninstrumented. The recorder refuses to append under an existing session/rank file; do not reuse it after a restart.

The measured interval includes synthetic input generation, forward/backward and optimizer work. The recorder drains prior GPU work before starting and waits for device completion before writing each event. PyTorch documents that [`torch.cuda.synchronize`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html) waits for kernels in all streams on the device. This makes completion timing explicit but can perturb performance; overhead has not been quantified and this method does not isolate collective time. The first five steps per rank are warmup by default. A failed or interrupted iteration emits no completion event. Small line-buffered JSON writes occur after the measured interval; missing records cannot be reconstructed from lifetime averages.

For a stopped recording outside the gateway, create a private manifest with `cluster_id`, `run_id`, `job_id`, `training_session_id`, `mode`, and `expected_ranks` (objects with `rank` and `node_id`). Then run:

```bash
uv run --locked python -m lens.progress_collection \
  --run-dir /path/to/stopped/run --manifest /path/to/progress-manifest.json \
  --output-dir spool/progress/batches --state spool/progress/producer.db --once
uv run --locked lens-publish --input spool/progress/batches \
  --endpoint http://127.0.0.1:8000/api/v1/batches --token-file secrets/publisher_token \
  --state spool/progress/publisher.db --once
```

SQLite state belongs on local disk; keep the raw files and closed outbox for recovery. The incremental reader waits for newlines, rejects changed/truncated sources and mismatched jobs/sessions/placements, and checks a 256 MiB demo state budget. Finalization rejects an incomplete trailing record rather than acknowledging it as a completed step. Keep publisher output directories separate for poller and progress producers. A killed writer may omit the interrupted step; counts describe recorded completions, not proof of complete workload coverage.

## Validation and current limitations

Completed-step validation: Slurm job `177015` used the updated private directory `~/lens_demo_progress_20261130_1`, completed successfully in 2 minutes 21 seconds on `g2.hpc.coe` and `g4.hpc.coe`, and released its allocation. It delivered 558 poller samples and 1,852 distinct completed-step events (926/rank) through the existing approved HTTPS tunnel. Ten warmup events were excluded; no events were flagged for local clock discontinuity. Pooled steady P95 was 92.1 ms. The stored event-ID set exactly matches both raw JSONL files; archive, count summary and reconciliation are in ignored `spool/hpc-demo-177015/`. This validates collection/delivery and observed timings, not overhead, cross-host clock accuracy, a slowdown baseline or network root cause. No replacement for Madhu's missing canonical instrumented workload was introduced.

Verified live run: Slurm job `176952` completed on `g2.hpc.coe` and `g4.hpc.coe` in 2 minutes 22 seconds. Each source CSV contained 278 measurements; 556 distinct sample IDs were emitted in 29 batches, including the final partial batch, and stored through the public HTTPS route. GPU utilization ranged from 0 to 100%; IB wait counters were present. Restarting the completed gateway reused its state without creating another batch or sample. The run artifacts and count reconciliation are retained locally under ignored `spool/hpc-demo-176952/`. No GPUs remain allocated by that completed job.

The new unit tests cover complete-record reads, restart identity, crash/outbox recovery, delayed sources, final flush, truncation, unsafe step alignment, receipt mismatch, acknowledgement loss, credential redaction, single-writer locks, and HTTPS URL validation. The separate disposable PostgreSQL suite continues to validate storage and queries.

The container suite reported 113 passing tests and the frozen-model failure described below. This includes an actual PostgreSQL test where CSV-to-publisher delivery commits remotely, loses the reply, restarts, receives the duplicate receipt, and stores only one sample. The minimal publisher image builds and runs both CLI entry points without ML/API dependencies. Streamlit rendering checks verify the real HPC recording; selecting its default historical end time includes all 556 samples and shows four charts, with step timing explicitly unavailable.

An earlier regression caught Saim's retrained artifact differing from `model/baseline-manifest.json`. The [inference worker](ingestion.md#asynchronous-saved-model-inference) now pins that artifact in a separate serving manifest and verifies active integrity and unchanged golden predictions; the original historical manifest is preserved. The current suite passes 161 tests. Transport remains model-independent. Live input adaptation is experimental, and independent model evaluation, incident confirmation/resolution and alerts remain later work.
