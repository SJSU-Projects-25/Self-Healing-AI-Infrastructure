# Cluster monitoring with ordinary SJSU access

The collector, API, model, retention, alerts and UI are our code. No existing
Grafana/Prometheus installation is required. Ashish has ordinary SJSU Slurm
access and no administrator account; implementation must work within that scope.

The earlier suggestion that cluster-wide node information required an
administrator was too broad. Direct collector deployment on every GPU node is
restricted, but the Slurm controller already exposes useful cluster-wide data.

## Verified December 1, 2026

Actual commands ran as the existing ordinary HPC account. Private raw outputs
and a normalized all-node table are under ignored `spool/access-exploration/`.
Those access probes were read-only. The ordinary-account feed described below
was deployed afterwards; it creates no GPU jobs, cron entries or privileged services.

| Information | Verified access and interpretation |
| --- | --- |
| All-node inventory | `scontrol --json show nodes` returned 70 unique nodes, including 45 GPU nodes / 57 configured GPUs across visible partitions. Inventory visibility does not grant allocation rights to private partitions. |
| GPU type/count and allocation | `gres`, `gres_used`, `tres` and `tres_used` expose configured and allocated GPUs, including assigned indices where provided. An allocated GPU is not necessarily busy. |
| CPU capacity/allocation/load | Core counts, allocated CPUs and scheduler-reported load are available beyond our allocation. Slurm 23.11 JSON `cpu_load` uses hundredths: 7 corresponds to CLI `CPULoad=0.07`. Load is not CPU utilization percent. |
| Node memory | Configured schedulable RAM, reserved RAM and reported free RAM are visible. Configured RAM is not necessarily physical capacity; free RAM is not available RAM or application memory pressure. Do not derive a physical memory-use percentage from these fields. |
| Availability and downtime | State flags, partitions, boot/start times, drain/down reasons and reason-change timestamps are visible. DOWN/NOT_RESPONDING/UNKNOWN nodes may retain old measurements; the normalized example withholds their load/free-RAM values. |
| Queue/allocation metadata | `squeue` exposes running/pending scheduling metadata; 14 other GPU jobs were visible in the check. `PrivateData=none` is configured, but individual RPCs still enforce access rules. Avoid collecting commands, environments, job files or unnecessary personal identifiers. |
| Our live job accounting | `sstat --allsteps --jobs=178202` returned per-step CPU time, average/peak RSS, disk I/O, pages and virtual memory. Job accounting frequency is configured as 30 seconds; this is not a one-second GPU/IB telemetry source. |
| Other users' live step statistics | A single ordinary `sstat` request for another GPU job returned zero rows and `Invalid user id` errors. No alternative authentication or access bypass was attempted. |
| Measured GPU utilization/memory from accounting | Accounting configuration names `gres/gpumem` and `gres/gpuutil`, but neither field was populated in the 19 records returned by the one-day check. Configuration names alone do not establish usable measured GPU data. |
| Direct non-allocated-node GPU query | One strict-host-key, noninteractive SSH/nvidia-smi attempt to idle g5 stopped because its host key was not in trusted known hosts. Authentication/node access was not reached. This is unverified, not proof that SSH access is denied. Host-key checks were not disabled. |

A second structured inventory read returned no API errors and changed load for
35 nodes, reported free RAM for 49 nodes, and some allocation/state fields. This
is dynamic scheduler data, not just a static hostname list. Exact per-node
measurement age is not provided by these node records; the controller's global
`last_update` is not a per-node telemetry timestamp. Poll time must be labeled as
when our collector observed the scheduler report, not when the node measured it.
The two-node allocation limit does not restrict these read-only inventory calls.

The `gpuqs` partition itself has 22 configured nodes / 33 configured GPUs and
partition QoS `gpu2nodes` with `MaxTRESPU=node=2`. Broader controller visibility
includes other partitions, which have separate allocation policies.

## Implemented ordinary-account scheduler feed

Use two complementary data sources:

1. Our own lightweight **scheduler collector** now runs on the login host. It reads the
   structured controller inventory and bounded queue summaries every
   60 seconds, publishes `scheduler-v1`, and persists five-minute summaries
   plus the latest node report per bucket. Summaries have no automatic expiry. It needs no GPU allocation, root,
   per-node SSH, or new monitoring infrastructure. Continued login-host polling
   must follow site policy; no claim of guaranteed unattended uptime is made.
2. Keep the existing **detailed workload collector** for authorized allocations.
   It supplies measured GPU utilization/memory, InfiniBand rates and completed
   training steps to the existing saved-model/incident pipeline.

The secondary **All nodes** navigation view shows all visible nodes. The default
**Live GPU & ML** view remains focused on measured GPU telemetry, model labels,
incidents and alerts. Scheduler inventory includes: configured/allocated
resources, scheduler load/free RAM, availability and downtime reasons. Overlay
high-resolution collector metrics on matched allocated nodes. Clearly distinguish
scheduler state, collection coverage and model health. Node names in scheduler
records and collector hostnames need an explicit unambiguous alias mapping.

Scheduler snapshots must remain separate from GPU measurement batches. Never
send CPU load or GPU allocation percentage into the existing GPU model as GPU
utilization, invent missing fabric/step metrics, or label unobserved nodes
healthy. Model status for missing qualified inputs remains unavailable/not
evaluated. Scheduler DOWN/DRAIN/NOT_RESPONDING events can support separate
operational alerts once their transition/freshness policy is implemented.

The scheduler collector, storage/API contract and inventory UI are deployed.
Scheduler-specific transition alerts are not implemented; existing browser/in-app
alerts still follow qualified model incidents from workload collectors.

## Additional enrichment and remaining limits

Per-GPU activity/memory/temperature/power and InfiniBand counters outside our
allocation were not established as available. Direct access would require a
verified permitted connection or a site-approved broader collector deployment.
Other users' completed training-step measurements cannot be inferred from public
scheduler metadata. The existing model's multi-GPU/concurrent-job mapping still
requires qualification even if more raw measurements become available.

The backend and login-side publisher currently depend on the laptop/VPN/private
SSH route. Durable hosting and restart policy are separate availability work.
Full privileged node services are an optional route to richer telemetry, not a
prerequisite for the cluster-wide scheduler view available to this account.


## Run and recover the feed

Schema head is `0008_scheduler_feed`. Back up the application database before
upgrading, then rebuild/restart API, workers and console together. Scheduler
snapshots use publisher-only `POST /api/v1/scheduler`; readers use
`GET /api/v1/scheduler`. The browser proxy allows only the GET and keeps its
reader credential server-side. No scheduler report enters model inference.

On the HPC login host, from a private uploaded project root with the site's
Python 3.11/Pydantic environment and a private `publisher_token`:

```bash
# Foreground, suitable as the command in a private tmux session:
bash scripts/start_scheduler_feed.sh
```

The script reads the existing `demo_endpoint` batch URL and derives
`/api/v1/scheduler`. Alternatively set `LENS_SCHEDULER_ENDPOINT` to that exact
endpoint. The deployed private reverse route remains login-local port 18000.
The launcher uses the site's default Python activation path; `LENS_ACTIVATE`
can override it. It does not invoke sbatch, srun or node SSH. No cron was installed.

The collector's local `/tmp/lens-scheduler-<uid>/scheduler.db` must stay off NFS.
Use the same owned state directory on restart, with one process owning it.
`--hostname-suffix hpc.coe` adds explicit aliases for this SJSU deployment;
conflicting aliases fail validation rather than silently join the wrong node.
The outbox retains up to one hour and an 8 MiB pending-payload budget, expires
oldest records with persistent counters, and removes only acknowledged,
duplicate or superseded reports after matching their receipts. SQLite uses full
synchronization/auto-vacuum. Collector state/logs are separate from GPU run state.
`--once` supports a foreground smoke test without installing a service.

The API serializes five-minute bucket updates. A newer timestamp replaces that
bucket's last report and contributes once to cluster count/sum/min/max values;
a matching retry is a duplicate, and an older report is explicitly superseded.
Out-of-order older reports do not contribute to aggregate means. Single-collector
ordered delivery is the supported operating mode. Each historical node report
is the last accepted sample in its bucket, not a per-node interval mean or full
per-poll archive. Default chart history is 24 hours with five-minute means.
Reports more than an hour old or future-dated beyond five seconds are rejected.
A feed older than 180 seconds, or with stale receipts, is marked stale. The UI
retains last inventory but withholds current load/free RAM; offline nodes also
withhold those fields. GPU allocations and scheduler availability are never
presented as measured GPU utilization or ML health. Unknown state flags use a
neutral style. Filters operate locally on scheduler inventory; workload chart
filters and model alert scope remain separate.

Validation: real API/UI inventory 70 nodes / 45 GPU nodes / 57 configured GPUs,
zero JavaScript errors/phone overflow, plus a deliberately unavailable delivery
port followed by restart and successful queue drain with zero drops. The GPU
workload had already completed and no additional allocation was requested.
The private deployment/root/state paths and credential ID are recorded in
`secrets/scheduler_feed.json`; code in Git alone does not restore those secrets,
VPN/SSH sessions, `/tmp` state or the Mac application database.
