# LENS product direction

November 30, 2026. Initial users: ML infrastructure/platform engineers and GPU-cluster operators. The commercial hypothesis is a software investigation workspace for distributed GPU jobs: identify the affected allocation, locate a suspicious interval, compare peers, correlate supporting signals, and produce an evidence report with safe next checks. Customer demand and willingness to pay still need validation.

## What the rendered dashboard revealed

The initial Streamlit page defaulted to the current wall-clock window after the demo stopped. It showed zero samples and empty statistics even though 556 measurements were stored. A large header and several controls preceded the charts. The average hid different phases of the capture; raw IB deltas had no polling-interval normalization; a single missing step metric made every sample look flagged. Operators had no direct path from a graph to evidence or a suggested check.

The actual capture illustrates the distinction we need to explain. Overall GPU activity was 38.3%, approximately 61.3% of valid observations were below 10%, and both GPUs reached 100% activity in the middle of the recording. Those facts support inspecting the busier interval separately from the quiet portions. They do not establish wasted GPU hours, model efficiency, a faulty node, or network-caused training slowdown.

## What Aria Networks contributes to the design

Aria describes a hardware/software system combining switches, host and fabric telemetry, and specialized agents. Its software emphasizes contextual investigations that bring together metrics, topology and diagnostics, followed by recommended or guided actions. It markets on-demand visualizations rather than requiring operators to assemble every view manually. These are the vendor's product descriptions and performance claims, not capabilities independently validated here. [Aria product overview](https://arianetworks.com/product), [platform announcement](https://arianetworks.com/articles/aria-launch).

The useful design principle is a connected investigation: a signal should lead to supporting evidence, relevant context and the next diagnostic action. Our proposed initial position is software that works with existing Slurm/InfiniBand infrastructure and restricted user permissions. Competing on switch telemetry resolution or autonomous fabric tuning would require hardware access, data and validation this project does not have. The proposed differentiation is a shorter, more reproducible investigation for job owners and platform operators; this requires design-partner testing.

## Keep the resource and workload questions together

Grafana recommends consistent observability strategies: utilization, saturation and errors for resources; rate, errors and duration for services or user-facing outcomes. The implication for LENS is to pair GPU/fabric signals with measured job progress instead of treating utilization alone as the outcome. [Grafana dashboard guidance](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/best-practices/).

| Operator question | Useful evidence | Current capability |
| --- | --- | --- |
| Which jobs and nodes are observed? | Allocation identity, GPU inventory, original capture time, source freshness | Captures and expected node/GPU channels; whole-cluster inventory and scheduler lifecycle are unavailable |
| Is the low average concentrated outside busy work? | Aligned activity timeline, per-node distributions, selectable intervals | Available as observation-level analysis |
| Does one peer behave differently? | Same-window comparisons, per-rank step/collective durations | GPU activity spread is available; a slow-rank attribution is not |
| Is networking affecting training? | Step latency/throughput aligned with NIC and switch queue/credit signals | Port packet/wait rates are available; impact and fabric cause are unestablished |
| Is capacity misallocated? | GPU memory capacity, SM activity, scheduler requests, job throughput | Used memory is available; capacity and efficiency claims need more context |
| What should I check next? | Evidence, bounded hypotheses, diagnostic steps, affected scope | Transparent inspection rules and exportable evidence; no automated remediation |

GPU utilization from `nvidia-smi` describes the fraction of its sample period with one or more kernels executing. It is not a measure of model FLOP utilization. DCGM supplies additional SM, tensor, memory and link metrics, but profiling support and privileges vary; NVIDIA documents administrative requirements for profiling counters. Collection plans must fit the actual cluster's hardware and permission model. [NVIDIA GPU-utilization definition](https://nvidia.custhelp.com/app/answers/detail/a_id/3751/kw/resolution), [DCGM profiling metrics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html#profiling-metrics).

InfiniBand transmit-wait counters indicate ticks when the port had data to transmit but did not send it due to credit/arbitration conditions. Converting them into a percentage or claimed lost bandwidth requires additional device and link semantics. The console preserves native ticks and normalizes by the measured polling interval; it does not claim link saturation. [Linux InfiniBand counter ABI](https://kernel.org/doc/html/latest/admin-guide/abi-stable.html).

## Interface and architecture decision

Use a dedicated React/Next.js console for the investigation workflow, retaining FastAPI/PostgreSQL as the data source. The local server reads a cluster-scoped reader token from a private runtime file; the browser never receives it. Keep Streamlit as the existing recorded-data research tool. This is an evolution of the local application, with no public frontend deployment or new cloud database.

The console provides a default recorded window, explicit live following, per-node comparisons, a GPU activity map, aligned zoomable charts, normalized packet/wait rates, evidence drawers, a capture list, instrumentation coverage and report export. All values come from stored samples. Findings are deterministic inspection rules with evidence and suggested checks, not model incidents or causal diagnoses.

Grafana remains a useful integration target for teams that already operate Prometheus/DCGM. A future exporter or supported data-source integration should reuse the same definitions and workload identity. Adding another telemetry database solely to restyle the current demo would create operational work without filling the measurement gaps. Reconsider storage/rollups after measuring sample volume, query latency and retention needs in pilots.

## Instrumentation priorities

1. **Preserve and identify the allocation.** The first device-context slice now carries GPU UUID/model and observed memory capacity through `telemetry-v2`, with matched memory ratios and explicit historical unknowns in the console. It preserves memory total already present in older CSVs and adds identity fields to new poller recordings. Complete device/port identity, collector version, job owner/team, requested resources, rank placement and scheduler lifecycle next. Observed device context alone is not a whole-cluster or scheduler inventory.
2. **Measure training progress causally.** Record completed steps with real completion timestamps per rank, step/collective duration, useful throughput and input-pipeline timing. Mark asynchronous collection gaps explicitly. Keep future observations out of earlier features.
3. **Complete resource context.** Collect CPU/RAM, power, temperature, throttling and hardware errors where permitted. Add DCGM profiling through an administrator-supported deployment when available; do not require unsupported privileges on restricted HPC workers.
4. **Connect fabric evidence.** Capture link capacity, counter-unit provenance and topology; integrate switch/queue telemetry when operators can supply it. Keep shared-port scope distinct from per-job attribution.
5. **Validate detection.** Reconcile Saim's retrained model with its versioned manifest, evaluate corrected feature semantics on held-out jobs, and measure episode-level false alerts and detection delay before exposing healthy/contended incident labels.

## Commercial release gates

The present deliverable is an investigation prototype. A paid pilot should demonstrate that an engineer can locate a known slow episode, identify the affected scope and produce a defensible investigation faster than their existing workflow. Test healthy work, planned pauses, input stalls, genuine network contention, missing telemetry and recovery across several independent jobs. Measure investigation time and correctness; use real customer workload/billing inputs for any savings claim.

Before a shared or hosted product, implement organization isolation, end-user authentication, RBAC, audit events, credential rotation, encryption/retention controls, restore drills, ingest/query quotas and upgrade/rollback procedures. Exercise multiple GPUs per host, MIG where supported, long jobs, source replacement, gateway failover and collector overhead. The current local console deliberately has no end-user sign-in and must stay on loopback.

Validate the buyer and workflow with platform teams and cluster operators before choosing pricing. Useful pilot questions include who owns the performance incident, how often it occurs, what evidence is missing today, which actions are permitted, and what outcome would justify paying. No customer contacts, signups or infrastructure purchases are part of this implementation.
