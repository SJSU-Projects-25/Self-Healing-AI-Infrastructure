# Start training with live monitoring

LENS now reads recordings on the GPU node that writes them and publishes them
from there. Live delivery no longer waits for another machine to see shared
files. The existing server still classifies measurements and manages incidents.

## One command

On the SJSU login host, from a current private source deployment:

```bash
LENS_JOB_MINUTES=8 LENS_JOB_NODES=2 \
  bash scripts/start_monitoring.sh -- python -u src/communication_demo.py
```

The command submits a finite training job, starts collection and delivery, and
prints its Slurm ID, live run ID and <http://127.0.0.1:3000/>. Open **Live GPU & ML**
on the Mac hosting the application. Browser alerts require explicit opt-in.
The example reserves two real GPUs for synthetic training plus a short controlled
network test; see [the demo](contention-demo.md). It releases them when done.

Replace the command after `--` with useful training work. For model labels, that
program must record completed steps with `src.training_progress.ProgressRecorder`
using the exported `LENS_PROGRESS_DIR` and common training session ID; see
[workload instrumentation](live-workspace.md#run-a-monitored-workload-on-sjsu).
An uninstrumented program still yields GPU/IB measurements, but compatible step
inputs may be unavailable and labels will be withheld. Defaults remain two
one-P100 nodes, two CPU cores and 8 GiB per task, with a one-hour allocation.
This launcher supports one training rank/GPU per node. It disables automatic
Slurm requeue: a new allocation should use a new job/run after recovering any
old pending data. Multi-GPU placement, requeue and preemption recovery are not
qualified by this experiment.

## Prerequisites

- Upload current `lens/`, `scripts/`, `src/`, `pyproject.toml` and `uv.lock` into a
  private deployment. Keep the scoped `publisher_token` and `demo_endpoint`
  private; they are not in Git. Use the site's supported Python/CUDA/PyTorch
  environment. No collector model artifact or inference runtime is needed there.
- Start the private Mac API/model/incident stack and the normal VPN/SSH route.
  The current route maps login-host `127.0.0.1:18000` to Mac API port 8000.
- Compute nodes must have an existing **noninteractive, verified SSH connection**
  to the login host. The tested route is `coe-hpc2`; `LENS_RELAY_HOST` selects a
  different verified relay. Host-key checking stays enabled. Do not copy SSH
  private keys or disable host verification to make the launcher work.
- For a reachable HTTPS API, set `LENS_ENDPOINT` normally; no SSH forward is
  created. Plain HTTP is accepted only on loopback. This feature creates no
  publicly listening service and does not expose the console or database.

A CPU-only probe on g2 verified that direct login-host port 18000 was unreachable,
but a loopback-only SSH forward to that port returned API readiness 200. Both
allocated nodes then used that route in the real experiment. These facts are
machine/site prerequisites, not guarantees for another account or cluster.

## What localhost means on this route

The publisher POSTs to `http://127.0.0.1:<temporary-port>/api/v1/batches` on its
own GPU node. The launcher opens that local port with an SSH `-L` forward to
login-host `127.0.0.1:18000`. The pre-existing Mac-to-HPC SSH connection has a
reverse `-R` forward mapping that login-host port back to Mac `127.0.0.1:8000`,
which Docker publishes to the API container. The VPN VM carries the SSH
connection. These are different loopback addresses connected by configuration,
not automatic discovery of the laptop. The API still authenticates each batch.

## How delivery and cleanup work

Each node gets a private local directory named
`/tmp/lens-node-<uid>-<job>-<restart>-<rank>`. The poller, completed-step recorder,
SQLite journals and bounded logs all use local disk. Each node publishes its own
measurements and steps using the existing authenticated batches and receipt
checks. A global rank manifest preserves the distributed job placement even
though publishers run independently.

Five-second windows use a half-second collection grace period on this path.
Inference initially waits one second for arrival ordering and can defer missing
completed-step inputs for up to fifteen seconds after receipt. Alerts poll every
two seconds independently of the five-second metric refresh. The model still
needs 30 seconds of contiguous eligible history; no health
label or threshold is overridden. XFS-backed local `/tmp` was verified on both g2 and g4. The publisher retains the existing one-hour,
256 MiB outbound bound **per node**, with explicit oldest-first loss accounting.
Raw recording quotas and log bounds still apply separately.

For the current private route, each node creates its own loopback SSH forward
through the login host. A lost forward is retried on the same local port while
the publisher buffers. Losing the Mac/API route also causes normal durable
publisher retries. A collector or recording failure stops its owned workload
rather than let it train silently without collection.

When training exits, the node stops its poller and allows 30 seconds for delivery
to drain. It closes the gateway and writes a private, checksummed archive plus
`node_<rank>.json` to the shared result directory. The archive excludes the
publisher token. Shared storage is now for final recovery artifacts and status,
not the live telemetry path.

The detached login-host coordinator waits for every node's outcome. Pending
archives are restored onto login-host local disk, cursors are relocated without
changing batch identities, and delivery resumes. Recovery rejects traversal,
links, checksum conflicts and oversized archives. Only after every stream drains
does the coordinator authenticate `stopped` or `failed`; workload failures or
recorded losses cannot become successful completion. Final metadata is
`results/<job>/collection.json`. No new server schema, wire format or model
version is required.

## Recovery and limits

API outages during training are buffered within the age/byte limits. After the
allocation ends, the coordinator retries closed-archive delivery for up to an
hour. A failed drain leaves the state and archives available. Restart the same
coordinator on the login host, with the same private deployment and endpoint:

```bash
python -m lens.node_drain --root "$PWD" --job-id JOB_ID --nodes 2 \
  --endpoint "$(cat demo_endpoint)"
```

`LENS_RELAY_HOST`, the API route and user authentication must still be available.
Only one coordinator/recovery process may own a job's state. Never place active
SQLite journals on shared NFS, delete pending state or reuse another run's IDs.
The published endpoint and state directories are outside Git. A node wrapper
can return exit 75 for incomplete delivery even when training returned zero;
check `workload_returncode` and the coordinator's final report to distinguish
training failure from delivery availability.

A forced allocation kill or node reboot can happen before archival. The node's
local journal may survive, but access and disk persistence after release depend
on the site. Missing node outcomes leave the run unfinalized; silence is not
success. No hard-kill/reboot guarantee or multi-day qualification is claimed.
Closed job directories/archives still need an operational retention policy;
this change does not delete historical evidence automatically.

Publisher credentials are copied into each private node directory at startup.
Changing the shared token file does not replace an already-running node's copy;
closed-archive recovery uses the current shared credential. Coordinate rotation
with a new monitored run when live delivery must continue without interruption.

## Timing and acceptance

For the initial acceptance episode, measure receipt time minus measurement time,
prediction processing time, incident event time, and first browser observation
separately. Rendered-source freshness measures when a new source timestamp first
appears, with second-rounded timestamps counted conservatively. It is not a
per-sample chart-render SLA. The proposed post-warmup targets are observed source
freshness within ten seconds and a confirmed-problem handler alert within twenty
seconds of the controlled phase beginning. Native OS/email delivery is separate.

Run `178302` on g2/g4 completed naturally and recovered both confirmed incidents.
It delivered 1,102 measurements and 25,826 completed steps in 438 processed
batches, with zero failed/pending processing or outbound losses. Node-to-API
measurement delivery P95 was about 6.1 seconds (maximum 6.6); rendered-source
freshness P95 was 6.7 seconds (maximum 7.0). Browser-handler confirmation was
18.9 seconds after the contention phase began; recovery was 21.0 seconds after
the recovery phase began. The model produced 602 healthy/360 contention outputs,
120 warmup and 20 unavailable records. Private evidence and the subsequent
lifecycle-freshness verification are recorded in [the current handoff](project-info.md).


Latest faster-build verification: `178311` completed naturally with 1,104
measurements, 25,818 steps and 438 completed batches; all delivery/processing
queues drained with zero losses. Both confirmed incidents recovered, and exactly
two confirmation/two recovery handler notifications were recorded. Confirmation
was 13.7s and recovery 14.4s from planned phase boundaries.
Rendered-source freshness P95 was 7.3s, with a 15.7s outlier. Receipt
latency also had a ~19s tail. These results support the initial **observed P95**
freshness and confirmation targets, not a strict maximum or production SLA.
The intermediate 20.8s confirmation miss remains recorded rather than omitted.
There is no independent model accuracy, causal-overhead or hard-kill claim.

Refresh an already-open dashboard once after deploying this console build to
load the independent two-second alert poll. Metric/chart refresh stays at five
seconds; component polling does not reload the page. Final current-source
verification is 265 Python/PostgreSQL and 30 production-browser cases.
