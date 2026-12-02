# Live communication-contention demonstration

This is a real, bounded experiment, not scripted model output. Read
[the plain-language explanation](project-explained.md) first.
For first-time setup and a complete operator walkthrough, use the
[team user guide](team-user-guide.md).

Use the current [node-local launcher](node-streaming.md) and normal private VPN/SSH/API route and upload the current source to a
separate private project root as described in [live monitoring](live-workspace.md).
The root needs the scoped publisher token and endpoint. Do not overwrite an
active deployment. Start the normal API, model and incident workers and console.

From that uploaded root on the SJSU login host:

```bash
LENS_JOB_MINUTES=8 LENS_JOB_NODES=2 \
  bash scripts/start_monitoring.sh -- python -u src/communication_demo.py
```

The program allocates one P100 on each of two nodes, two CPU cores and 8 GiB RAM
per task, and releases them when the finite program exits. It trains a small
synthetic distributed linear model with 64 MiB of parameters. Completed training
steps include gradient exchange and optimizer work. The saved diagnostic model
continues running on the API side; it is never changed by the experiment.

Use a source deployment with periodic managed-recording sync and the server's
bounded wait for late completed steps and the incident suspicion batch-boundary
fix. Freshly processed suspicion evidence must survive long enough for the next
batch to confirm it; unknown samples and true measurement gaps still break the
streak. The first hardware test exposed delays
of up to 34 seconds without sync; it detected contention but could not establish
reliable incident recovery. Do not use that older deployment as the final demo.

The measured phases start after training initializes:

| Phase | Default duration | Activity |
| --- | --- | --- |
| Baseline | 90 seconds | Distributed training, collection and live classification |
| Network competitor | 90 seconds plus short connection/margin overhead | Training continues; `ib_write_bw` sends bidirectional traffic between the same allocated nodes, capped at 16 Gbit/s per direction |
| Recovery | 90 seconds | Competitor exits; training and collection continue |

The client starts two seconds after the server. Phase markers are planned
windows; the RDMA log and exit status establish whether competing traffic
actually ran successfully. Setup and perftest margins mean traffic boundaries
do not match phase markers exactly. A tool error fails the experiment rather
than pretend contention occurred. A dedicated port range avoids the training
bootstrap port. Signal cleanup terminates the competitor; Slurm also owns all
processes in the allocation. Runtime is finite, with an eight-minute hard ceiling.

The rate can be reduced using `--rate-gbps` (1–16). Baseline/recovery durations
are bounded to 60–180 seconds, and contention to 30–120 seconds. The program
requires exactly two allocated nodes and checks the target against Slurm's
node list. It uses the tested `mlx4_0` port 1 device; other hardware requires
verification first. `ib_write_bw`, the site's PyTorch/CUDA environment and RDMA
permissions must be available. Rate limiting reduces load but does not isolate
the shared fabric: other network users can still be affected. Never run an
unbounded stress tool or modify global traffic control for this demonstration.

## What to show and record

Open the primary **Live GPU & ML** dashboard. Enable browser alerts if desired.
Observe normal labels, packet/wait/step graphs, actual abnormal predictions if
any, incident confirmation, then recovery. Optional SMTP must be configured
separately; [email delivery](email-alerts.md) is disabled by default.

Preserve the run/job IDs, allocation state, demo phase files, RDMA logs and exit
codes, reader predictions/incidents/event times, dashboard screenshots and
notification-handler evidence. The gateway must finish uploading and the API
must record a terminal collection outcome. Check delivery/processing failures
and outbound loss counters. Do not delete local state before reconciliation.

Measure injection-to-first-abnormal-output, sustained-confirmation time and
observed dashboard/notification time separately. The first 30 seconds are model
warmup. Five-second batching, server processing and five-second sustained
confirmation make this near-real-time. Browser alerts poll every two
seconds; actual OS delivery needs an open tab and user permission.

**A successful network test does not guarantee Label 2.** Accept only the actual
saved-model output. If normal training is already labeled abnormal, or the
competitor produces no sustained abnormal predictions, record that as a model
qualification gap. Do not force a label, change thresholds to fit one demo,
change recorded measurements or present a replay as a live hardware result.
The original archived-contention fixture remains a separate reproducible model
pipeline check, not evidence that this fresh experiment succeeded.


## December 1 acceptance result

Run `gpu-job-178252` on g2/g4 produced healthy predictions, actual Label 2 during
the bounded network competitor, two confirmed incidents, then healthy predictions
and recovery of those same incidents. The real dashboard's headless notification
recorder captured exactly two confirmation and two recovery notifications with
no JavaScript errors. Phase-relative handler delays were about 18.4 seconds for
confirmation and 21.3 seconds for recovery. This verifies the application handler,
not actual macOS notification delivery or an SMTP inbox.

The complete private evidence/report is under `spool/contention-demo/178252/`;
`secrets/contention_demo.json` identifies the deployed collector, backend and state.
Cloning Git does not copy those artifacts. The original port-collision failure,
missing-step/recovery limitation and intermediate suspicion-expiry failure are
preserved as qualification history in the handoff. No saved-model thresholds
were tuned for the experiment. This is one successful episode, not independent
production accuracy or arbitrary-stall coverage.

Final reconciliation: Slurm COMPLETED/0:0, API `stopped`, 1,102 measurements,
25,678 completed training steps, 361 processed batches, zero failed/pending work
or outbound losses, and both GPUs released. Model outputs: 599 healthy,
363 contention, 120 warmup and 20 unavailable. Two incidents recovered and three
short suspicions were dismissed. All stored prediction identities match the
sample count; closed gateway totals match API telemetry/progress totals.

Shared-file/processing lag is still variable: final step-delivery tails reached
about 35.7 seconds despite a roughly 5.9-second median after startup. The successful
alert timing is not an instant-detection guarantee. Incident status can briefly
alternate stale/confirmed at the measurement-age threshold while batches arrive;
initial notification deduplication prevents repeated confirmation messages.
