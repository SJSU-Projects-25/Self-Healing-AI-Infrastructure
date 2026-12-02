# LENS team user guide

Run distributed GPU training, watch its live measurements and model predictions,
introduce a short network slowdown, and see an alert followed by recovery.
This guide uses the current **node-local** launcher and private SSH connection
to a laptop-hosted server. It requires ordinary Slurm access, not administrator
access. Slurm is the cluster's system for reserving resources and running jobs.

**First time:** follow sections 1–7 in order. **Already configured:** use the
[repeat-run checklist](#8-repeat-run-checklist). For a short explanation of the
project, read [LENS in plain language](project-explained.md).

## 1. Understand what you are running

Distributed training splits work across GPUs. They exchange updates over the
network; slow communication can make training wait. LENS measures GPU activity,
InfiniBand network counters and completed training steps. A saved diagnostic
model classifies those measurements. Sustained abnormal predictions become
incidents that users can inspect and receive alerts about.

The demo trains a small synthetic model. A separate, already-trained diagnostic
model runs on the server; the demo does not retrain it or force its predictions.
Automatic repair and arbitrary CPU/job-dependency diagnosis are not implemented.

| Where | What runs there | Commands in this guide |
| --- | --- | --- |
| Your laptop | Docker: API server, PostgreSQL, model worker, incident worker, retention worker and React UI | **Laptop** |
| HPC login host | Job submission, private SSH relay and final upload coordinator | **HPC login** |
| Two Slurm-allocated GPU nodes | Training, telemetry collectors and live publishers | Started automatically; do not launch training on the login host |
| Laptop browser | Live graphs, predictions, incident banners and optional browser notifications | **Browser** |

```text
GPU node: training + measurements + completed steps
    -> authenticated batches through a private SSH connection
HPC login host: relay
    -> reverse SSH connection to your laptop
Laptop API -> database -> model worker -> incident worker
    -> React dashboard, in-app banner and optional browser notifications
```

Each machine has its own `localhost`. The collector posts to a temporary
`127.0.0.1` port on its GPU node. The launcher forwards it to login-host
`127.0.0.1:18000`; your laptop's reverse SSH connection forwards that port to
laptop `127.0.0.1:8000`. Docker delivers the request to the API. The GPU node
does not discover your laptop automatically. See [the route details](node-streaming.md#what-localhost-means-on-this-route).

Monitoring runs only while your training job runs. The demo reserves two real
P100 GPUs and uses them substantially, plus two CPU cores and 8 GiB per node.
Its rate-limited network competitor can affect shared network traffic. Use a
finite, site-permitted experiment; do not leave it running continuously.

## 2. Check access and source prerequisites

On the laptop, install Git, Docker with Compose, Python 3.11 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Start Docker.
Use your own SJSU VPN/Duo and HPC account. The tested SSH host is
`coe-hpc2.sjsu.edu`. Students must use the **Student-SSO** VPN profile.

If another work VPN must remain connected, the current development installation
uses an Ubuntu VPN VM. Its setup, SSH configuration and keys are private machine
state, not a capability supplied by cloning this repository. Ask the deployment
owner for the connection procedure or use your normal university VPN connection.
Enter passwords and Duo approvals directly in the authentication client.

Obtain the current source from the maintainer through the team's approved Git
transfer. The node-local implementation is on `feat/hpc-demo-delivery`, through
commit `442c41b` or a descendant containing it. A local commit is not necessarily
on the remote. Do not assume an older `main` checkout has this workflow.

**Laptop — from the repository root:**

```bash
git status --short
git log -1 --oneline
git merge-base --is-ancestor 442c41b HEAD
docker compose version
uv --version
```

The ancestor check must exit successfully. Check the handoff if the maintainer
has supplied rewritten history instead. Git does not carry the database,
credentials, VPN VM, SSH sessions or previous experiment evidence.

The HPC environment needs Slurm, `tmux`, Python 3.11, Pydantic 2, CUDA-enabled
PyTorch and `ib_write_bw`. The tested environment is
`/fs/atipa/app/rl9.x/python3/3.11.7/bin/activate`; the demo uses P100 GPUs and
`mlx4_0` InfiniBand port 1. Other hardware needs qualification.

**Important:** compute nodes must already be able to SSH noninteractively to
`coe-hpc2` under your account, with verified host keys. Laptop-to-HPC password
login alone does not establish this. Use the site's approved authentication
method; never copy private keys or disable host-key checking to bypass it.

## 3. Start the server and UI

### First setup on a new, empty installation

These commands create a database and credentials. If you already have a LENS
database or `secrets/` files, use the next subsection instead. Keep one Compose
project name throughout: it determines which database volume you use.

**Laptop — repository root:**

```bash
uv sync --locked --extra inference --extra api
uv run --locked --extra api lens-admin init-local-secrets
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion up --build -d --wait api

docker compose -p lens-local-ingestion run --rm --no-deps \
  --volume "$PWD/secrets:/output" api lens-admin create-reader \
  --name "team local console" --cluster-id sjsu \
  --token-file /output/reader_token

docker compose -p lens-local-ingestion run --rm --no-deps \
  --volume "$PWD/secrets:/output" api lens-admin create-publisher \
  --name "team GPU demo" --cluster-id sjsu \
  --token-file /output/publisher_token

docker compose -p lens-local-ingestion --profile worker --profile console \
  up --build -d --wait api worker incidents retention console
```

The reader lets the UI read data; the publisher lets the collector upload it.
They are separate credentials scoped to cluster `sjsu`. Record the printed
credential IDs privately for later revocation. Initializers refuse to overwrite
existing secret files. Never print tokens, put them in Git or paste them into chat.

### Resume an existing installation

Keep its matching secrets and database volume. Do not rerun secret creation.
For unchanged source, start services using the final Compose command above.
For a code/schema upgrade, finish/drain active runs, back up the database, build
images, migrate and restart as described in the
[upgrade procedure](live-workspace.md). Current schema is `0009_email_delivery`.
Do not remove volumes or regenerate database passwords to fix startup errors.

### Verify startup

**Laptop:**

```bash
curl --fail http://127.0.0.1:8000/health/ready
docker compose -p lens-local-ingestion --profile worker --profile console ps
```

Readiness must return HTTP 200. API and console should be healthy; `worker`,
`incidents` and `retention` should be running. An exited, successful migration
container is normal. Open <http://127.0.0.1:3000/>. An empty dashboard is expected
before the first upload. The API reference is <http://127.0.0.1:8000/docs>;
query endpoints require a reader credential. PostgreSQL has no published port.

## 4. Connect the cluster to your server

Keep the laptop awake, Docker running and VPN connected through final upload.
The commands below assume direct university VPN access. Replace the account
placeholder before running them. For a VPN VM, use your verified SSH alias and
configuration instead, consistently in every SSH command.

**Laptop — terminal A:**

```bash
HPC='YOUR_SJSU_ID@coe-hpc2.sjsu.edu'
ssh -N -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=2 \
  -R 127.0.0.1:18000:127.0.0.1:8000 "$HPC"
```

Complete normal SSH authentication and host verification. A quiet terminal is
normal: leave it open. This opens only a loopback listener on the login host.
If port 18000 is already in use, identify the existing forward with its owner;
do not kill unrelated sessions or silently use somebody else's server.

**Laptop — terminal B:**

```bash
HPC='YOUR_SJSU_ID@coe-hpc2.sjsu.edu'
ssh "$HPC"
```

**HPC login:**

```bash
curl --fail http://127.0.0.1:18000/health/ready
source /fs/atipa/app/rl9.x/python3/3.11.7/bin/activate
python -c 'import sys, pydantic, torch; print(sys.version); print(pydantic.__version__, torch.__version__)'
command -v tmux sbatch srun ib_write_bw
sinfo -p gpuqs
```

Readiness must return HTTP 200 from HPC too. Do not check for a CUDA device by
running GPU work on the login host. GPU checks happen inside the allocation.
If needed, validate compute-to-login authentication in a short site-approved
CPU-only allocation before paying the cost of the demo:

```bash
srun --partition=gpuqs --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=1G --time=2 ssh -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o ConnectTimeout=5 coe-hpc2 true
```

This requests no GPU and must exit zero. It checks one scheduled node, not all
future placements, and may queue or be disallowed by site partition policy.
If it fails, resolve authentication/host verification through the normal site
procedure; the monitored demo cannot work around it.

## 5. Deploy the collector sources once

Use a new private directory for this version. Never overwrite an active source
deployment. The example below intentionally fails if `~/lens-team-demo` already
exists; choose another directory name consistently for an additional version.

**Laptop — terminal B, exit the HPC shell first; repository root:**

```bash
(
set -euo pipefail
ssh "$HPC" 'mkdir -m 700 "$HOME/lens-team-demo"'
git archive HEAD lens scripts src pyproject.toml uv.lock \
  | ssh "$HPC" 'tar -xf - -C "$HOME/lens-team-demo"'

ssh "$HPC" 'umask 077; set -C; cat > "$HOME/lens-team-demo/publisher_token"' \
  < secrets/publisher_token
ssh "$HPC" 'umask 077; set -C; printf "%s\n" \
  "http://127.0.0.1:18000/api/v1/batches" > "$HOME/lens-team-demo/demo_endpoint"'
)
ssh "$HPC"
```

The archive contains committed source at `HEAD`, excluding local recordings,
caches and uncommitted edits. Transfer only the publisher token, not the whole
`secrets/` directory. The model
artifact stays on the server. The destination directory is private and both
configuration files are mode 0600. A publisher token belongs to the database
where it was created: a teammate using their own new server needs their own token.

**HPC login:**

```bash
cd "$HOME/lens-team-demo"
source /fs/atipa/app/rl9.x/python3/3.11.7/bin/activate
python -c 'import lens.node_monitor, lens.node_drain; print("Collector imports OK")'
test -s publisher_token && test -s demo_endpoint
```

Stop here if a prerequisite fails. Do not install model dependencies or run the
training command on the login host. If your site's activation path differs, set
`LENS_ACTIVATE` to the approved activation script before launching.

## 6. Run the live contention-and-alert demo

**Browser — before submitting:** open <http://127.0.0.1:3000/>, use the primary
**Live GPU & ML** view and click **Enable browser alerts**. Allow browser/OS
notifications and keep the tab open. In-app alerts work without that permission.
Opening the page after an incident is already confirmed does not produce a
retroactive browser notification.

**HPC login — deployed source root:**

```bash
LENS_JOB_MINUTES=8 LENS_JOB_NODES=2 \
  bash scripts/start_monitoring.sh -- python -u src/communication_demo.py
```

Save the printed Slurm job number. The run is `gpu-job-JOB_ID`, and the detached
upload coordinator is in tmux session `lens-job-JOB_ID`. Replace `JOB_ID` with
the actual number in later commands. Submission can return while Slurm is still
waiting for resources; no live GPU data is expected during that wait.

| Stage | What you should see |
| --- | --- |
| Queued / initializing | Slurm pending or starting; then newly timestamped GPU, memory, network and completed-step measurements |
| First 30 seconds of usable history | Model `warming_up`; missing inputs can remain `unavailable` |
| Baseline: 90 seconds after training initialization | Training without the competitor; inspect actual labels and step durations |
| Contention: 90 seconds plus connection margins | Bounded bidirectional RDMA traffic, capped at 16 Gbit/s per direction, between only your allocated nodes; inspect network activity and actual model outputs |
| Sustained abnormal evidence | Suspected then confirmed incident, in-app banner and eligible browser notification |
| Recovery: 90 seconds | Competitor stops, training continues; healthy evidence can recover the same incident and notify |
| Finished | Training releases GPUs; final uploads drain and the run becomes stopped, or explicitly failed |

The workload takes roughly five minutes plus queue/startup/drain time. Eight
minutes is the allocation ceiling, not a request to keep idle GPUs for eight
minutes. The launcher disables automatic Slurm requeue.

The three labels are **0 healthy**, **1 allreduce pause** (a communication-pause
pattern) and **2 InfiniBand contention**. They are model classifications, not
proof of root cause. Inspect completed-step timing alongside GPU/network graphs.
An incident needs at least five seconds of sustained eligible evidence and three
observations. Missing data must appear unknown, not healthy.

Metrics refresh every five seconds; alert transitions poll every two seconds
without reloading the page. Detection is near-real-time. In the latest verified
hardware episode, the browser handler observed confirmation about 13.7 seconds
after the planned contention boundary and recovery about 14.4 seconds after the
recovery boundary. This is an example, not a guaranteed deadline or OS delivery
measurement. See [timing evidence](node-streaming.md#timing-and-acceptance).

**A real competitor does not guarantee Label 2.** Record unexpected labels or a
missing alert as an experiment result. Do not force labels, edit measurements or
tune thresholds merely to make the demo look successful. If the RDMA tool fails,
the experiment fails rather than pretending competing traffic occurred.

The secondary **All nodes** view shows scheduler inventory. It does not provide
direct measurements or predictions for nodes outside your allocation. The
primary dashboard discovers uploaded live runs automatically; use its job/node
filters to focus on your job. Workspace alerts still cover all observed live
jobs independently of those chart filters. Use **History & evidence** to inspect
the saved run when live measurements have ended.

## 7. Verify completion and stop safely

**HPC login — deployed source root:**

```bash
JOB_ID=REPLACE_WITH_PRINTED_NUMBER
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed
tail -n 40 "results/slurm_$JOB_ID.log"
tail -n 40 "results/gateway_$JOB_ID.log"
python -m json.tool "results/$JOB_ID/collection.json"
```

For a successful natural run, verify all of the following:

- Slurm reports `COMPLETED` with exit code `0:0` and no allocation remains.
- `collection.json` exists with `collection_state: stopped`, both nodes drained,
  zero workload return codes and no recorded outbound losses.
- The UI shows the saved run's predictions and incident history, and processing
  has no pending/failed work. Delivery completion and inference completion are
  separate checks; allow server processing to catch up.
- Record the job/run ID, code revision, phase/RDMA logs, actual labels, incident
  confirmation/recovery times and screenshots. Distinguish an in-app/browser
  handler result from a native OS notification or email inbox result.

No `collection.json`, an exit code 75 or a stale dashboard is **not** proof of
successful completion. Check `results/<job>/node_0.json`, `node_1.json` and the
gateway log. Pending closed archives can be recovered by the coordinator; see
[recovery instructions](node-streaming.md#recovery-and-limits). Only one
coordinator should own a job at a time. Preserve archives and pending state.

To stop early, cancel **your own job only**:

```bash
scancel "$JOB_ID"
```

Keep the server and SSH route open for drain/recovery afterwards. Cancellation
or a hard time limit may interrupt archival; verify outcomes rather than assume
every last sample was saved. After finalization and processing, close the reverse
SSH terminal with Ctrl-C. To stop the laptop stack while retaining its database:

```bash
docker compose -p lens-local-ingestion --profile worker --profile console down
```

Run that last command on the **laptop**. Never add `-v`, delete the secret files
or remove pending journals as routine cleanup.

## 8. Repeat-run checklist

Once setup is complete, a normal demo needs only these steps:

1. Laptop: start Docker and the API, worker, incidents, retention and console
   services using section 3's final Compose command; verify API readiness.
2. Reconnect VPN and the reverse SSH forward from section 4. Verify login-host
   readiness. Keep the laptop awake and the forward open.
3. Browser: open **Live GPU & ML**, enable browser alerts before contention and
   keep the tab open.
4. HPC login: enter the current private deployment directory and run section 6's
   one-command demo. Save its new job/run ID; do not reuse an old run's state.
5. Observe the real baseline, contention, alert and recovery. Verify section 7's
   scheduler, upload, processing and incident outcomes before stopping services.

To monitor your own useful training instead, replace the command after `--`.
For diagnostic labels, instrument completed steps with
`src.training_progress.ProgressRecorder`, using the exported `LENS_PROGRESS_DIR`,
common `LENS_TRAINING_SESSION_ID` and correct rank/world size. Follow
[workload instrumentation](live-workspace.md#run-a-monitored-workload-on-sjsu)
and the bundled workload as an example. An uninstrumented job can provide GPU
and network graphs while model labels remain unavailable. This launcher supports
one GPU/training rank per node and at most two nodes; other layouts are unqualified.

## 9. Troubleshooting

| Symptom | Check / next action |
| --- | --- |
| Laptop readiness fails | Docker is running; use Compose `ps` and `logs --tail=50 api migrate postgres`. Preserve the database and its matching secrets. |
| Laptop ready, HPC readiness fails | VPN, SSH authentication and terminal A's reverse forward; port 18000 must lead to your server. |
| Node SSH/collector fails | Verified noninteractive compute-to-login SSH, relay hostname, site runtime and Slurm/RDMA logs. `LENS_RELAY_HOST` selects a different verified relay. |
| Job pending; empty graphs | Check `squeue` and its pending reason; wait for allocation. Do not submit repeated duplicate GPU jobs. |
| Job running; no advancing timestamps | Check node/gateway logs and route readiness. Check publisher scope and API responses. The All nodes view is not evidence of collector delivery. |
| HTTP 401 / 403 | Invalid/revoked publisher, token from another database, or mismatched cluster. Reader and publisher tokens are not interchangeable. |
| HTTP 409 | Conflicting/reused batch or run identities; investigate rather than deleting state or changing saved payloads. |
| Ready API, no predictions | Model worker running; inspect processing queue, completed-step coverage and 30-second history. Genuine gaps can restart warmup. |
| Abnormal label, no confirmed incident | Check sustained eligible evidence, measurement gaps and incident worker. One abnormal point is insufficient. |
| Banner but no browser notification | Enable alerts before the event; keep tab open; check browser/OS permission and focus settings. Initial load, replay, stale/future and duplicate events are suppressed. |
| No email | Disabled by default. Configure and start the optional SMTP worker separately; browser opt-in does not enable email. |
| Training ended, run still live/stale | Inspect coordinator, node outcomes and pending archives. Slurm completion alone does not finalize uploads. Restore the route and follow recovery instructions. |
| Slow/stale display | Compare measurement and processing timestamps; inspect route and worker backlog. Silence is unknown, never healthy. |

## 10. Email, retention and current limits

Email is optional and **disabled until sender credentials are configured**.
Follow [email setup](email-alerts.md) to configure your team's recipient and TLS
SMTP sender privately, apply schema 0009 and start the separate worker. No real
SMTP inbox delivery has been verified yet. Do not promise email in a demo until
you have tested the actual provider and recipient inbox. Browser notifications
require an open tab; they do not provide closed-tab push delivery.

During delivery outages, each node retains up to one hour / 256 MiB of outbound
data and retries. Oldest-first drops are counted if those bounds are exceeded.
Raw recordings and logs have separate bounds; a recording/collector failure
stops its owned training workload. Forced termination or a node reboot before
archival can lose final local data. This is bounded buffering, not unlimited
storage or a permanent monitoring service.

On the server, ordinary raw data is retained for 24 hours before eligible data
becomes five-minute summaries. Label 2 and incident evidence, including adjacent
context, stay detailed indefinitely. Completed HPC archives need separate disk
management; server retention does not clean those directories. Backups, storage
monitoring, independent model accuracy and long-run/restart qualification remain
operational work. Do not expose the local UI or database publicly.

For deeper operation, use [node-local delivery and recovery](node-streaming.md),
[contention experiment details](contention-demo.md),
[scheduler-only coverage](cluster-rollout.md) and
[the current project handoff](project-info.md). Recorded replay is useful for
pipeline checks, but must stay marked replay and does not test live alerts.
