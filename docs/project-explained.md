# LENS in plain language

To run it yourself, follow the [team user guide](team-user-guide.md), including
setup, live contention, alerts and completion checks.

When several GPUs train one model together, each GPU does part of the work.
They regularly exchange updates before continuing. Imagine two people writing
one report: both must finish their section before they can agree on the next
version. If one person is delayed, the other can spend time waiting too.

A busy communication link can cause that kind of delay between GPUs. A paused
worker or an overloaded CPU can also slow training, but similar symptoms do not
always have the same cause.

**LENS watches a training job while it runs and helps the user notice and
investigate communication problems.** It does not need to reserve GPUs forever.

## What happens during a job

1. **Training runs on the allocated GPUs.** The normal workload does the useful
   work. Our demonstration uses a small synthetic training program instead of
   a valuable training run.
2. **A small collector watches each allocated node.** It reads GPU activity,
   GPU memory and InfiniBand communication counters. A few lines in the training
   program record how long each completed training step took. The collector
   starts and stops with that job.
3. **Measurements go to our server in five-second batches.** The collector sends
   them from the GPU node through the private connection; the live path no longer
   waits for shared files to become visible elsewhere. A bounded local buffer
   handles temporary delivery outages. It keeps at most an hour of pending data
   within its byte budget; longer outages can discard old data, with loss counts.
4. **The saved model classifies compatible measurements.** Its current patterns
   are Label 0: healthy, Label 1: communication pause, and Label 2: InfiniBand
   contention. Missing inputs remain unavailable, rather than being called healthy.
5. **Sustained abnormal predictions become an incident.** The dashboard shows
   affected nodes, graphs and model evidence. Users receive an in-app alert and
   can enable browser notifications. Optional email delivery needs SMTP setup.
6. **Recovery is recorded too.** Detailed Label 2/incident evidence is protected
   long term. Ordinary raw history lasts 24 hours, then five-minute summaries
   preserve its trends.

The server is using an already trained diagnostic model to make predictions.
It is not retraining that model during every monitored job. The GPU training
workload and the server's diagnostic model are two different programs.

## What works, and what still needs evidence

The job → collector → live upload → saved-model prediction → incident → dashboard
path works. Recorded real measurements also exercise contention and recovery
through the actual model without forcing labels. See the current fresh-demo
results and limitations in [the handoff](project-info.md).

This is **near-real-time**, not instant. The model needs 30 seconds of contiguous
usable history first. Five-second uploads, processing and five seconds of
sustained abnormal evidence add delay before confirmation. Metric panels refresh
every five seconds, while alerts check every two seconds. Missing data or a backlog can make detection slower or unavailable.

The model recognizes learned patterns. A Label 2 prediction is evidence worth
investigating, not proof of a particular broken cable or guilty process.
General CPU failure detection, arbitrary job dependency tracking, automatic
repair and production accuracy guarantees are not implemented. A hung job with
no fresh completed steps may be marked unavailable rather than Label 2.

The secondary **All nodes** view uses scheduler information from outside our
allocation. It does not turn those nodes into directly monitored GPU jobs.

## The live demonstration

We run a finite, two-GPU training workload, first normally, then with a short,
rate-limited network competitor between the same allocated nodes, then normally
again. We record when the competitor runs and compare that with real model
predictions, incident confirmation, dashboard alerts and recovery.

The experiment succeeds as an alert demonstration only if the actual model
produces sustained abnormal evidence and an alert is observed. A slowdown alone
is not enough, and we never replace the model's output with a scripted label.
The demo reserves real GPUs and uses shared network capacity while active.


## Start a monitored training job

The [one-command workflow](node-streaming.md) starts your training program and
collectors together and prints the dashboard link. The server is already running
as a separate service. When training finishes, collectors drain their buffers,
the server records the final outcome, and the GPUs are released. Closed recovery
archives help deliver pending data after a temporary server outage.

The first node-local test showed new source measurements on screen in about
seven seconds and confirmed the controlled communication problem in about
nineteen seconds. Those are measured examples; outages, model warmup and new
workloads can change the delay. Actual OS/email delivery needs separate setup.


On the latest tested build, the controlled problem reached the alert handler in
about 14 seconds and recovery in about 14 seconds. Most observed on-screen source
updates were within about seven seconds; a slower update still occurred. Treat
these as measured examples, not guarantees for every job or network condition.


## How the cluster reaches a backend on your laptop

`localhost` means the computer where that connection is made. The GPU node's
localhost and your Mac's localhost are different addresses. Configured SSH
forwards connect them:

```text
GPU collector POSTs to its localhost:<temporary port>/api/v1/batches
    → SSH forward to HPC login-node localhost:18000
    → reverse SSH forward to your Mac localhost:8000
    → API container
```

The Mac-to-HPC SSH connection runs through the VPN VM. The collector does not
need to discover the Mac's IP address: the configured forwarding route carries
its requests back through that connection. Requests still require a scoped
publisher token. Your Mac, API, VPN and tunnels must stay available for live
delivery; temporary outages use the bounded buffer and retries.
