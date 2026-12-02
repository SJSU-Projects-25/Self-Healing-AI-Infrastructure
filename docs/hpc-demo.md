# HPC to laptop demo

For ordinary workload-lifetime collection, use [`scripts/start_monitoring.sh`](live-workspace.md#run-a-monitored-workload-on-sjsu). The scripts below retain their bounded synthetic-demo behavior. The new default UI auto-discovers live job sources; **History & evidence** handles saved runs and five-minute summaries. No cron or permanent node service is installed.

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

### Private SSH forwarding (verified on the replacement Mac)

With the API running locally and an authenticated HPC SSH connection, keep a
loopback-only reverse forward open from the Mac:

```bash
ssh -N -F /path/to/private/ssh_config \
  -R 127.0.0.1:18000:127.0.0.1:8000 sjsu-hpc
```

If using an existing SSH master, `ssh -F /path/to/private/ssh_config -O forward
-R 127.0.0.1:18000:127.0.0.1:8000 sjsu-hpc` adds the forward. On HPC, use
`http://127.0.0.1:18000/api/v1/batches` as the publisher endpoint and verify
`http://127.0.0.1:18000/health/ready`. The loopback HTTP connection travels
through authenticated, encrypted SSH to the Mac. Publisher authentication is
still required. This exposes no public API or UI and works through the SJSU
VPN VM/jump host. SSH forwarding must be permitted by the site; losing the
SSH connection makes delivery unavailable until it is restored.

The replacement Mac uses OpenConnect 9.21 in an Ubuntu VM with Student-SSO,
browser/Duo login and systemd-resolved integration. Its private SSH configuration,
VPN reconnect instructions, deployment root and credential IDs are under ignored
`secrets/`; passwords and browser cookies are not stored in the runbook.

### Optional public demo tunnel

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

- `lens/__init__.py`, `lens/contracts/`, `lens/replay.py`, `lens/collection.py`, `lens/progress_collection.py`, `lens/publisher.py`, `lens/spool.py`;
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

### One-hour rolling outbound buffer

`start_hpc_demo.sh` now selects `--rolling-spool` on the combined gateway.
Standalone batch/publish commands keep their archival behavior. Rolling mode
owns its `outgoing/telemetry` and `outgoing/progress` subdirectories beside the
local SQLite journals. It refuses replay producers or output directories outside
that state directory. Historical source CSVs/JSONL, existing archives and server
data remain intact. New opt-in managed raw segments have the separate retirement
policy below.

The rolling gateway retains unsent observations for at most one hour at each
maintenance pass, with a combined 256 MiB retained state/payload budget. Age
checks use measurement time and local queue time, so an old backlog or a future
source clock cannot retain data indefinitely. It expires whole immutable batches;
a five-second batch crossing the cutoff can lose a few newer observations too.
At capacity it drops oldest pending data and keeps collecting. Allow disk headroom
for a bounded read, one HTTP operation and SQLite's transient journal overhead.

After a matching durable receipt, it commits outbox retirement before unlinking
and syncing the payload directory. Retirement tombstones finish cleanup after a
crash; the next producer sequence and source cursors are retained. Journaled
samples/events and retired acknowledgement entries are removed too, and SQLite
reclaims their pages. A lost HTTP reply retries the same identity; no receipt
means no acknowledgement cleanup. A changed or symlinked retired file is retained
as an error rather than deleting unrelated content.

`spool-status.json` in the state directory reports pending batches, retained
bytes, acknowledged counts and age/capacity drop counts and timestamp bounds.
Those bounds summarize loss across the run; they do not claim one continuous
gap. Counters survive restarts. A completed run with expired/dropped data returns
75. Backend/authentication failures back off up to 60 seconds while collection
and expiry continue. Malformed payload quarantine and multi-run scheduling are
still pending. The API/worker's existing gap and warmup rules withhold health
when retained evidence is insufficient.

For an allocation longer than the short demo, an approved execution location
can run the gateway until all source completion markers arrive and the buffer
is delivered or expires:

```bash
python scripts/run_demo_gateway.py --root "$DEMO_ROOT" --job-id "$JOB_ID" \
  --endpoint http://127.0.0.1:18000/api/v1/batches --nodes 2 \
  --schema-version telemetry-v2 --with-training-progress --rolling-spool \
  --state-dir "$APPROVED_LOCAL_STATE/lens-$JOB_ID" --max-seconds 0
```

The supplied demo defaults to a three-minute allocation and 140 seconds of collection.
`LENS_DEMO_SECONDS=3600 bash scripts/start_hpc_demo.sh` requests a 61-minute
allocation for a one-hour collection target, with bounded synthetic training
inside that interval. The wrapper accepts 60–86400 seconds and retains the
existing two-node/P100 defaults; it does not create recurring jobs.
The standard `src/run_node.sh` now uses poller `--duration 0` to collect for its
workload's lifetime, cleans up both child processes, and preserves failure/signal
exit status. The poller's existing finite default remains unchanged; zero is an
explicit signal-driven mode. Worker collection remains allocation-scoped.

An unlimited gateway lifetime requires the explicit rolling flag and a private
local state path. Do not put active SQLite on NFS. Site approval for a persistent
login-node process is still required. Raw recordings have a separate opt-in
segment policy below; old archival modes remain append-only and unbounded.
Approved storage and multi-day validation remain necessary.
Always-on collection outside allocations needs administrator-supported services.

Legacy `health-v1` batches can be forwarded with explicit cluster/job/GPU flags only after their writer stops (`--once`). They retain replay mode and historical alignment warnings. Watching Madhu's non-atomic legacy JSON outputs directly is deliberately unsupported. Use the new batcher for live delivery.

### Managed raw recordings and child logs

New demo submissions enable `LENS_ROLLING_RECORDINGS=1`. The poller also accepts
`--rolling-recordings`; custom workloads can pass `rolling=True` to
`ProgressRecorder`. The default standalone poller/recorder behavior is unchanged.
Use a fresh run/output directory and the current source package (`lens/` plus
`src/` on `PYTHONPATH`); managed mode refuses to overwrite an existing stream.
Archival batcher CLIs and gateways without rolling mode reject managed segment
directories rather than silently omit their data.
`LENS_ROLLING_RECORDINGS=0` keeps source archives for a future demo instead.

Each managed stream writes numbered CSV/JSONL files in its own
`<original-filename>.segments/` directory. A segment closes at 4 MiB or after
60 seconds when another record arrives. The writer retains at most 16 segments
(**64 MiB per stream**, plus small status/seal metadata); a fully disconnected
gateway can hit the segment-count limit in about 16 minutes even below the byte
ceiling. This is separate from a backend outage: while the gateway is running it
continues journaling/removing raw segments even if delivery is unavailable.
A 64 MiB filesystem free-space reserve is checked before writing, at most once
per second. OS quota/write errors also stop collection. The node wrapper stops
training if collection fails; it preserves nonzero child exit status.

A synced, atomically published seal makes a segment eligible for retirement.
The rolling gateway unlinks it only after a committed cursor covers every byte;
its observations remain in the local durable outbox until receipt or explicit
outbound expiry. It then forgets that file cursor to bound metadata. After source
completion, fully consumed final segments can also be removed if a terminated
writer could not seal them. Partial trailing records remain errors with their
source retained. Interrupted cleanup resumes from the committed cursor. CSV rows
carry a writer session and monotonic sample sequence so changing segments does
not reset model continuity; training event/session/rank identities stay unchanged.
Symlinked managed inputs/seals are rejected. Existing research files are excluded.

`status.json` per writer records cumulative segment/record/byte counts and errors.
It is refreshed at segment boundaries and orderly close, so counts can lag a
currently active or abruptly terminated writer; it is not a per-record receipt.
If the gateway cannot keep up, raw quota/free-space failure stops the job instead
of silently discarding unread raw data. This is deliberately different from the
outbound retry buffer, which may drop its oldest unsent measurements visibly.

Poller, training and gateway stdout/stderr use `lens.bounded_log`: three files
of at most 1 MiB each per child (current plus two backups), with a free-space
reserve. Old log text rolls off; log-write failure stops the child. Signals reach
the owned process group and failure codes propagate. The submission/Slurm log
contains only bounded wrapper notices and diagnostics; Slurm/site-generated text,
server storage, accumulating completed run directories and historical archives
are outside this policy. Reuse requires explicit archival/cleanup of old runs;
there is no automatic deletion of prior experiments. `src/run_node.sh` enables
the same child-log bounds when `LENS_ROLLING_RECORDINGS=1` is set.

The demo poller's bounded log includes `/usr/bin/time -v` CPU/RSS statistics.
Together with observed polling intervals these measure collector resource use;
they do not establish causal training slowdown without paired control runs.

## Longer allocations and cron feasibility

Inspected December 1, 2026 using account-scoped Slurm queries and non-submitting
`sbatch --test-only` validation. Current GPU partition limits are:

| Partition | Maximum requested wall time | Validation |
| --- | --- | --- |
| `gpuqs` | 2 days + 1 hour | One-P100 request accepted by `--test-only` |
| `gpuqm` | 7 days + 1 hour | One-P100 request accepted by `--test-only` |
| `gpuql` | 14 days + 1 hour | One-P100 request accepted by `--test-only` |

These are scheduler ceilings, not guaranteed start times, uninterrupted service,
or approval to hold idle GPUs for monitoring. The partition QoS `gpu2nodes`
limits per-user nodes to two. Slurm has QoS preemption/requeue configured; jobs
can be interrupted. Requeue eligibility does not extend an exhausted time limit
or make current workload/progress state automatically restart-safe. No long
allocation, recurring submission or automatic requeue loop was installed.

The login host has `crontab` and an active `crond`; this user had no crontab.
No cron entry was added. A scheduled submission still queues, obeys wall-time and
resource limits, may overlap an existing run, and cannot grant GPU access outside
an allocation. Login-host cron/persistent service policy has not been established.
Attach a continuous collector to real training allocations; obtain site approval
for an always-on gateway/node service. Use longer queue requests only for an
appropriate authorized workload, using managed recordings and approved storage.

Real bounded test `178147` used one P100 on g2 for 75 seconds, with a hard
two-minute allocation limit and poller `--duration 0`. The submission SSH command
exited before subsequent checks showed increasing CSV counts. Explicit SIGTERM
stopped the poller cleanly; Slurm completed 0:0 and no jobs remained queued or
running for this account. All 150 CSV records match stored API sample counts;
16 batches completed with zero pending/processing/failed work. No loss counters
were recorded, retained outbound state was 72 KiB, and both closed SQLite
journals pass integrity checks. No training workload was run; all model outputs
are correctly unavailable without completed-step evidence. This verifies
terminal-independent collection inside an allocation, not multi-day reliability,
preemption recovery, cron execution or continuous all-node monitoring.

Private scheduler evidence and bounded experiment artifacts are under ignored
`spool/hpc-lifetime-experiment/`. Current observed configuration takes precedence
over older login-banner queue summaries; recheck before another deployment.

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

December 1 managed-recording verification: the final suite passes **210 tests**
against disposable PostgreSQL; Mac native tests pass **155** with 55 PostgreSQL
cases explicitly skipped. Lint, formatting, shell syntax and diff checks passed.
Short job `178148` completed 0:0 on g2/g4, delivered 558 samples/1,740 steps,
removed fully consumed raw segments, retained 128 KiB outbound state, and had no
pending/failed batches or drops. Its private automated audit verifies contiguous
sample sequences 0–278 on each node and step sequences 1–870 per rank, with
matching API/outbox counts, SQLite integrity and a readable post-run database
backup. Evidence is in `spool/hpc-segment-trial/audit-178148/`.

One-hour job `178150` completed successfully (0:0, elapsed 3,601 seconds) on g2/g4
and released both P100s. It delivered **14,396 samples and 77,220 steps** in
**2,412 completed batches**, with zero dropped/pending/failed work. Per-node
sample sequences 0–7,197 and per-rank step sequences 1–38,610 are contiguous;
no managed CSV/JSONL segments remained after final durable retirement. A
two-minute reverse-SSH delivery-route interruption built a backlog (83 pending
batches observed) and fully recovered while collection continued. The API stayed
running; this was an endpoint-unreachable drill rather than a database stop.

`spool/hpc-segment-trial/audit-178150/report.json` has `passed: true`, including
API/outbox reconciliation, queue drain, SQLite integrity, sequence checks,
Slurm release, raw/log bounds and a readable private post-run database backup.
Both pollers reported 21,620 KiB max RSS and roughly 1.9–2.0% of one CPU core
(67.8/70.4 CPU seconds including child CPU accounting). Polling mean was ~0.50015s,
P95 0.5001s and maxima 0.918s/0.844s. The checkpoint-observed raw storage maximum
was 552,445 bytes; it is not continuous peak tracing. Resource usage does not
establish causal training overhead or total concurrent-child memory.

Actual model outputs for this live run are 10,137 healthy, 120 warming up and
4,139 unavailable. Delivery success never converts missing model evidence into
a health label. The worker processed all 14,396 observations. Pinned source
manifests, snapshots, logs and private recovery state are in that parent folder.
A later standalone-CLI guard does not change the trial's enabled rolling path.
Multi-day endurance, preemption recovery, off-host restore and causal training
slowdown remain unverified. No permanent service or recurring job was installed.


Latest November 30 rolling-spool validation: Slurm job `177516` completed with
exit 0 on g4/g5 and released both GPUs. Raw CSVs contain 279 + 280 measurements;
step files contain 613 events per rank. API storage matches all **559 samples
and 1,226 steps**, across 51 completed batches, with no failed/pending work.
Model eligibility reports 106 healthy predictions, 120 warming-up and 333
unavailable; successful delivery is not proof that every sample supports health
inference. The outbound spool has zero pending/retired payloads or journaled
records, zero drops, and 128 KiB retained cursor/counter state. All three closed
SQLite databases pass integrity checks. Private recovery evidence is saved in
`secrets/hpc-recovery/2026-11-30/177516/`; deployment/smoke logs are in
`spool/hpc-deployments/`. The collector is no longer running. This test used the
private SSH route above, not public ingress.

Current full PostgreSQL suite: **194 passed**; native suite: 140 passed with
54 database tests skipped without its disposable URL. Lint/format, shell syntax,
image rebuild and authenticated API/console readiness passed. Browser tests were
not repeated for this change. The older validation paragraphs below describe
previous checkpoints and do not override these results.

Completed-step validation: Slurm job `177015` used the updated private directory `~/lens_demo_progress_20261130_1`, completed successfully in 2 minutes 21 seconds on `g2.hpc.coe` and `g4.hpc.coe`, and released its allocation. It delivered 558 poller samples and 1,852 distinct completed-step events (926/rank) through the existing approved HTTPS tunnel. Ten warmup events were excluded; no events were flagged for local clock discontinuity. Pooled steady P95 was 92.1 ms. The stored event-ID set exactly matches both raw JSONL files; archive, count summary and reconciliation are in ignored `spool/hpc-demo-177015/`. This validates collection/delivery and observed timings, not overhead, cross-host clock accuracy, a slowdown baseline or network root cause. No replacement for Madhu's missing canonical instrumented workload was introduced.

Verified live run: Slurm job `176952` completed on `g2.hpc.coe` and `g4.hpc.coe` in 2 minutes 22 seconds. Each source CSV contained 278 measurements; 556 distinct sample IDs were emitted in 29 batches, including the final partial batch, and stored through the public HTTPS route. GPU utilization ranged from 0 to 100%; IB wait counters were present. Restarting the completed gateway reused its state without creating another batch or sample. The run artifacts and count reconciliation are retained locally under ignored `spool/hpc-demo-176952/`. No GPUs remain allocated by that completed job.

The new unit tests cover complete-record reads, restart identity, crash/outbox recovery, delayed sources, final flush, truncation, unsafe step alignment, receipt mismatch, acknowledgement loss, credential redaction, single-writer locks, and HTTPS URL validation. The separate disposable PostgreSQL suite continues to validate storage and queries.

The container suite reported 113 passing tests and the frozen-model failure described below. This includes an actual PostgreSQL test where CSV-to-publisher delivery commits remotely, loses the reply, restarts, receives the duplicate receipt, and stores only one sample. The minimal publisher image builds and runs both CLI entry points without ML/API dependencies. Streamlit rendering checks verify the real HPC recording; selecting its default historical end time includes all 556 samples and shows four charts, with step timing explicitly unavailable.

An earlier regression caught Saim's retrained artifact differing from `model/baseline-manifest.json`. The [inference worker](ingestion.md#asynchronous-saved-model-inference) now pins that artifact in a separate serving manifest and verifies active integrity and unchanged golden predictions; the original historical manifest is preserved. The current suite passes 161 tests. Transport remains model-independent. Live input adaptation is experimental, and independent model evaluation, incident confirmation/resolution and alerts remain later work.
