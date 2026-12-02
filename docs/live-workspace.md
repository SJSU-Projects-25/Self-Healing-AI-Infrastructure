# Live cluster monitoring

Open <http://127.0.0.1:3000/>. **Live GPU & ML** is the default primary view:
measured GPU/InfiniBand/training metrics, current model labels, incidents and alerts.
**All nodes** is a separate secondary navigation view for scheduler inventory;
see [scheduler feed operation](cluster-rollout.md#run-and-recover-the-feed).
The scheduler panel is fetched only when that view is opened. GPU dashboard panels and
model alert monitoring stay mounted while it is open. The default workspace refreshes automatically
across observed **live** jobs; replay runs never become current coverage.
The private backend must be running and reachable from the allocation gateway.
Cloning this repository does not restore credentials, VPN sessions or data.

For the project goal and how the pieces fit together, read [LENS in plain language](project-explained.md).
The finite hardware experiment is documented in [the contention demo](contention-demo.md);
[optional email delivery](email-alerts.md) stays disabled until SMTP is configured.

## What the dashboard means

Reporting requires a recent measurement **and** receipt (15 seconds), no clock
skew, and a collection that has not been finalized. Coverage concerns authorized
allocated sources, not all SJSU hardware. A completed allocation, stale feed,
failed API or missing model inputs cannot produce a current healthy claim.
Current classifications must also be at most 15 seconds old.

Status and chart requests refresh independently in the background. Existing graphs
stay mounted during slow requests and temporary errors, preserving scroll/focus;
chart errors mark the last successful data explicitly. Changing job/node/window
hides data from the previous scope. Recorded history does not refetch when the
live clock advances. Static controls and charts with unchanged inputs are reused.

The workspace shows GPU kernel activity, matched memory-capacity percentage,
InfiniBand packets/second and transmit-wait **native ticks/second**, and valid
completed-step mean/maximum. These are not compute efficiency, network bandwidth
or a reconstructed step P95. Warmup/clock-adjusted step durations are excluded.
Aligned graphs preserve missing buckets as gaps. Model cells expose counts by
version and withholding status; a mixed bucket is not continuous health.

Job/node/time filters affect charts and source coverage. Processing backlog and
cluster alerts cover all observed live jobs. Alerts poll every two seconds independently of those
filters; opt in with **Enable browser alerts**. Existing incidents establish a
baseline without notifying on every page load. Replay and stale/future
transitions are suppressed. Browser/macOS permission and an open tab are needed;
closed-tab push is not implemented. Investigation links open exact evidence
windows; saved run exploration is still available under **Job investigations**.

**History & evidence** includes replay captures and has older-job pagination.
Its time window ends at the selected job's last measurement. Select up to 31 days
at a time; effective aligned UTC bounds and resolution appear above the graphs.
Protected windows link to original detail. Legacy investigation/export endpoints
show retained raw evidence, not a reconstruction of expired ordinary detail;
a visible notice links back to complete summary history.

## Run a monitored workload on SJSU

**Current launcher:** [node-local live delivery](node-streaming.md) records and
publishes directly on each allocated node through a private SSH route. Shared
storage carries final status/recovery archives; the login coordinator closes the
run after all node streams drain. The shared-file gateway description below
also documents the older standalone/demo path and recovery primitives.


Use the existing VPN/SSH/private forwarding runbook in [hpc-demo.md](hpc-demo.md).
Upload sources into a new private project root, activate the site's Python
installation with the existing collector dependencies and your workload's GPU
runtime. Provide `publisher_token` (mode 0600) and `demo_endpoint` privately.
The endpoint is `/api/v1/batches`, using HTTPS or the documented loopback SSH
forward. Never put tokens in command arguments, Git or a browser.

From that project root on the login host:

```bash
LENS_JOB_MINUTES=60 LENS_JOB_NODES=2 \
  bash scripts/start_monitoring.sh -- \
  python -u src/ddp_workload.py --batch-size 16 --epochs 30000
```

This example runs the existing **synthetic training workload** on one P100 per
node. Replace the command after `--` with your workload; arguments remain argv,
without `eval`. The launcher uses the site's existing `gpuqs` partition,
one task/GPU per node, two CPUs and 8 GiB/task. Its default limit is one hour;
configure only within account/site limits. The ordinary SJSU account is limited
to two concurrent GPU nodes. The gateway's source mapping assumes GPU index 0
on these single-P100 nodes; other GPU layouts require an explicitly verified
mapping and model qualification before use.

The launcher prints `gpu-job-<Slurm ID>` and a private per-job tmux session.
Collection has no internal demo timer: it starts with the supplied workload,
monitors the poller, and stops/cleans children when the workload exits or Slurm
ends the allocation. A collector failure fails the owned workload rather than
silently train without collection. `MASTER_ADDR`, `MASTER_PORT`,
`LENS_PROGRESS_DIR` and `LENS_TRAINING_SESSION_ID` are exported. The bundled
training program uses them; another workload must use `ProgressRecorder` to
supply completed-step evidence. Without it the model may withhold labels.
Managed recordings sync to the shared filesystem at most once per second while
writing, in addition to seal/close syncs. A userspace flush alone allowed step
records to remain invisible to the gateway for over 30 seconds in the hardware
demo. The inference worker also defers a live batch with missing completed-step
inputs for at most 15 seconds after receipt when a training source is declared;
this does not consume failure retries or block work on other runs. It then
records genuinely missing inputs as unavailable. Incident suspicions and confirmations also get
up to ten seconds after fresh source predictions are processed to bridge batch
boundaries: a five-second upload contains less than five seconds of sample span.
Actual measurement gaps and unknown values still break continuity, and no further
processed evidence expires the suspicion. These bounds do not guarantee
an alert if the job stops completing steps.

In the older shared-file mode, a detached login-host gateway reads shared files, batches/publishes them and
keeps SQLite state on private **local** `/tmp` disk, outside NFS. It survives
the submitting SSH terminal. Managed raw segments, bounded child logs and the
one-hour/256 MiB outbound ring use the existing collection policies. On outage,
acknowledged data is retired and the oldest pending data expires with loss
counters. This is bounded replay, not a guarantee to retain every sample through
an arbitrarily long outage. A gateway disconnected from its raw input directory
can still exhaust the per-stream recording quota and stop the workload.

A GPU-read failure can produce an empty index `-1` row. When that node has
exactly one declared GPU slot, the batcher retains it in that slot with missing
GPU values, `read_error` quality and no fabricated device context. Ambiguous
multi-GPU placement or an unknown row containing GPU measurements is rejected.
This lets terminal error observations drain while the model withholds unsupported
classifications.

After scheduler completion and source drain, the gateway authenticates an
idempotent finalization request. The API records `stopped` or `failed`; silence
alone never proves scheduler completion. Already accepted duplicate batches
still return their original receipts after finalization; new batches require a
new run. An interrupted gateway can be restarted with the same root, job,
endpoint, run ID and local state directory. Its exclusive locks prevent two
publishers owning that state. The gateway explicitly resumes its existing owned
bounded log, retaining the same three-file rotation budget; ordinary node
logs still refuse accidental reuse. Post-allocation delivery/finalization retries are
limited to one hour, then exit 75 with state retained; unavailable status remains
explicit until delivery can be resumed.

This is allocation-lifetime monitoring. A laptop-hosted backend and private SSH
route still depend on laptop/network uptime. Cluster-wide scheduler monitoring can use our own ordinary-account login-side
collector: Slurm exposes node resources, load/free RAM and states beyond our
allocation. Detailed direct GPU/IB telemetry on unallocated nodes remains
unverified; node services or a verified permitted metrics source would provide
additional enrichment. Read-only Slurm inventory is not GPU utilization telemetry. The December 1 recheck of `gpuqs` reported 22 scheduler
nodes/33 configured GPUs (including unavailable nodes), with partition QoS
`gpu2nodes` limiting each user to two nodes. These are scheduler configuration
counts, not measured hardware health or the user's full access entitlement.
The user wants our own monitoring stack and has no known shared metrics endpoint.
[Verified access and cluster-wide rollout](cluster-rollout.md) therefore starts
with our own scheduler collector, requiring neither administrator access nor
extra GPU allocations. Node services are an optional enrichment path.
The UI explicitly labels reporting nodes/GPUs as **Allocation coverage**;
other cluster nodes have no collector in this deployment. Cron submissions
cannot bypass those resource limits. No cron or permanent HPC service
is installed by this launcher.

## When live data stops

Check the workload/allocation first (`squeue -u "$USER"`), then the detached
per-job gateway log, private VPN/SSH forward, API readiness and worker queue.
A completed allocation stops detailed GPU collection; the independent scheduler
feed cannot replace those measurements or model inputs. Start a new authorized
monitored workload to obtain a new live run. Reconcile an interrupted old gateway
using its original run ID and local journal before deleting any state.

The December 1 recovery run `gpu-job-178232` uses g2/g4, with a hard end at
17:39:45 Pacific that day. This is a bounded synthetic workload validation.
Private `secrets/gpu_live_recovery.json` records paths and the deployed source
hash; `spool/gpu-live-recovery/` holds API/browser evidence. These files do not
travel with Git and are not a permanent service. Previous `gpu-job-178202`
was reconciled and the API confirmed `stopped`. Run `178232` was later cancelled
to release its GPUs for the bounded contention experiments. Latest experiment
metadata is in `secrets/contention_demo.json`, evidence in
`spool/contention-demo/`, and current results in [the handoff](project-info.md).
Do not assume an older run remains active.

## Retention policy and recovery

Current head is **0009_email_delivery** (optional email receipts).
Schema **0007_live_workspace_retention** adds lifecycle metadata, metric/training
rollups and protected evidence windows. Back up the database before upgrading:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion exec -T postgres \
  pg_dump -U lens -d lens -Fc > /private/backup-location/pre-retention.dump
docker compose -p lens-local-ingestion --profile worker --profile console \
  up --build -d api worker incidents retention console
```

Use a private backup destination outside Git and verify its inventory. Stop old
workers during schema migration. A downgrade after compaction is refused;
restoring a pre-retention backup is required because discarded ordinary detail
cannot be regenerated from summaries. An inventory check is not a restore drill.

The `retention` service runs with the worker profile and bounded resources:

- Ordinary raw samples, predictions, completed steps and redundant envelopes
  become eligible only after **both measurement and receipt age exceed 24 hours**,
  plus the five-minute context safety margin.
- Five-minute summaries retain counts, sums, minima/maxima and model-version
  status/state counts. Means merge by counts, without averaging averages. Training
  summaries preserve valid/warmup/clock counts and valid duration/item totals.
- Any Label 2 (`ib_contention`) output or persisted incident protects its
  five-minute bucket and adjacent five-minute context across **all nodes in that
  run**. Detailed samples/predictions/steps and incident/event history have no
  automatic expiry in protected windows. Original research files remain untouched.
- Run and incident locks, inference leases, uncompleted/failed batches, missing
  predictions and incident checkpoints block unsafe retirement. Bucket summaries,
  raw retirement, receipt-envelope retirement and watermarks commit atomically.
- Immutable batch identity/hash/receipt metadata remains for retries. New late
  data below the compacted watermark plus its five-minute safety context is
  rejected with 409; import it into a new replay run. Do not change its live run
  identity and retry silently.

No automatic expiry applies to summaries or critical evidence; storage can still
grow. Monitor storage and failed processing. The worker makes progress one
five-minute bucket per transaction; it conservatively retains data during backlog.

Reader-scoped endpoints: `GET /api/v1/cluster`, `/cluster/history?start=&end=`,
and `/runs/{run_id}/history?start=&end=` (optional `node_id`). Current workspace
responses cap at 50 recent live runs/256 declared sources; histories cap at 32
source identities, approximately 2,000 time cells and 200 protected windows,
with explicit truncation and effective bounds. Live incidents are queried across
all scoped live runs independently of the recent-run cap. Chart history uses
five-second raw buckets when possible and at least five-minute buckets when
compacted data overlaps; protected raw is not double-counted beside its rollup.
`POST /runs/{run_id}/collection` is publisher-only, requires an owning batch and
accepts `{"state":"stopped"}` or `{"state":"failed"}` after the gateway drains.
It is not exposed through the browser proxy. Credentials stay server-side.

The model remains experimental. Current automatic actions are incident
persistence, in-app/browser alerts and evidence retention. No job termination,
rescheduling or other remediation is triggered by model classifications.
