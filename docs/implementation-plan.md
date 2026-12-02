# LENS System Design and Implementation Plan

Date: November 30, 2026. Status: approved to begin implementation. Each Git commit still requires the user's explicit approval.

LENS will monitor distributed GPU training on SJSU HPC, recognize suspected InfiniBand contention, distinguish it from application synchronization pauses, and present evidence and recovery in an external dashboard. The first release will extend Streamlit and use AWS Free Tier eligibility or available credits where practical. Any paid demo upgrade needs a concrete resource estimate and user approval.

The implementation will preserve the existing collector and trained model, establish reliable delivery first, and then enable externally computed predictions and incidents. The delivery sequence and proposed commit messages are in [the implementation backlog](implementation-backlog.md).

## 1 Scope and completion criteria

The first release includes allocation-scoped collection, five-second batches, reliable HTTPS transport, persistent storage, asynchronous inference, incident tracking, dashboard alerts, recorded-data replay, containerized external services, and reproducible deployment.

Automatic remediation, cluster-wide monitoring outside allocated resources, an LLM assistant, pause-subtype classifiers, additional fault classes, and highly available multi-host operation are deferred. The product must describe network findings as suspected contention: node port counters can include traffic from other jobs.

A release is complete when a fresh Slurm experiment produces external charts, confirms a verified contention episode once, resolves it after recovery, treats synchronization pauses as informational, and recovers from a publishing outage without duplicate measurements or false healthy status. A recorded replay must reproduce the same application flow for demonstrations when HPC resources are unavailable.

## 2 Baseline and integration constraints

| Existing component | Reuse and required integration |
| --- | --- |
| `src/telemetry_poller.py` | Keep GPU and IB collection; add explicit measurement quality and allocation/session identity as needed |
| `src/live_watch.py` | Reuse batching behavior; separate batch production from optional local inference; fix lifecycle and file handling |
| `src/live_replay.py` | Keep reference replay; route replay through the same ingestion contract as live collection |
| `src/*extensive_live.sh` | Reconcile deployed filenames and missing workload; add preflight and reliable shutdown |
| `model/health_monitor.py` | Reuse model loading and classification; repair event behavior and identity grouping |
| `model/train_health.py` and `train_label2.py` | Share causal feature code with inference and repair evaluation grouping |
| `dashboard_app.py` | Preserve recorded-data exploration; introduce live views backed by the query API |

The November review verified replay on job 90538: 1,440 rows, 946 healthy and 494 contention. Four existing model tests passed. These results establish a reference, rather than acceptance of future corrected feature semantics.

Confirmed issues include non-atomic batch writes, in-memory progress, no final-batch flush, potential omission of late-node samples, GPU identity loss during deduplication, a future-selecting step-time join, and incorrect class-continuity checks in event aggregation. The watcher also repeatedly reads the whole run and retains all predictions; its history argument does not bound total memory or I/O.

The submission script names `run_node_label2_extensive.sh`; this checkout contains `run_node_label2_extensive_live.sh`. Its `ddp_comm_workload_instrumented.py` dependency is absent. Recover and version the exact deployed workload before replacing it with another workload: changing the experiment can change the model's input distribution.

On November 24, HTTPS to httpbin succeeded from `coe-hpc2` and failed on allocated worker `g7`. Confirm shared storage, current gateway reachability, and the permitted publisher lifetime for the actual deployment. Permission to read files does not establish permission to run a persistent service on a login node.

## 3 Architecture decisions

| Decision | Proposed first release | Reason and revisit condition |
| --- | --- | --- |
| Database | PostgreSQL with typed measurement columns and retained JSONB batches | One transactional store for telemetry, delivery state, predictions, and incidents; add partitioning or a time-series extension only after profiling retention and query costs |
| API | Python FastAPI with Pydantic contracts | Explicit validation, generated API documentation, and reuse of the Python feature/model stack |
| Database access | SQLAlchemy, psycopg, and Alembic migrations | Controlled transactions and reproducible schema changes |
| Processing | Separate Python worker; PostgreSQL durable inbox | Ingestion and scheduling share a transaction; no broker is needed for the initial workload |
| Queue alternatives | Defer Kafka and SQS | Add SQS if independent AWS scaling is justified; Kafka requires a demonstrated streaming/replay need beyond retained batches |
| UI | Extend Streamlit and Plotly | User-selected first release; keep query API independent for a future React client |
| Containers | Docker images and Compose externally | Same services in development, CI, and the initial server deployment |
| HPC execution | Native Slurm scripts and locked/offline dependencies initially | Preserve site GPU, CUDA, NCCL, and IB integration; evaluate Apptainer only if installed and permitted |
| AWS deployment | One CPU-based EC2 host with Compose, persistent encrypted storage, and off-host backups | Reuse local deployment; benchmark eligible instance sizes and account credits before selecting resources |
| Infrastructure | Small Terraform configuration when cloud scope is approved | Reviewable resource changes, repeatable deployment, and explicit teardown |
| Notifications | In-application incident alerts first | A persisted alert feed satisfies the initial release; external channels are optional integrations |

PostgreSQL supports indexed JSONB and queue-oriented row locking with `SKIP LOCKED`. These capabilities support this proposal; they do not provide processing ordering or retry semantics by themselves. Those behaviors are specified below. See [JSON types](https://www.postgresql.org/docs/18/datatype-json.html) and [SELECT locking](https://www.postgresql.org/docs/18/sql-select.html).

Cassandra and DynamoDB remain alternatives if access patterns or scale justify a change. The first release benefits from relational constraints, transactions, and queries joining experiments, samples, predictions, and incidents. Database selection is an engineering choice for this workload, not a throughput claim.

## 4 Components and data flow

```mermaid
flowchart LR
    subgraph HPC[Slurm allocation and approved accessible host]
        W[Training and per-node collectors] --> C[Shared CSV and step-time files]
        C --> B[Lightweight batch producer]
        B --> S[Completed JSON spool]
        S --> P[HTTPS publisher]
    end
    P -->|Authenticated HTTPS| X[TLS reverse proxy]
    subgraph APP[Local Compose or AWS Compose]
        X --> A[Ingestion and query API]
        A --> D[(PostgreSQL)]
        D --> J[Inference and incident worker]
        J --> D
        U[Streamlit dashboard] --> A
        X --> U
        D --> K[Backup job]
    end
    K --> O[Private off-host backup storage]
```

The collector writes measurements for the training allocation's lifetime. An incremental reader creates immutable five-second batches without loading the ML model. Madhu's local predictor remains an optional comparison during migration. The producer can run with the job or on an approved accessible host; the publishing process runs where outbound HTTPS and service execution are permitted.

If gateway publishing is unavailable, an external SSH pull process copies completed batches into a local spool and uses the same publisher and API. It must use approved SSH authentication and host-key verification. No worker internet access, root privileges, SSH private keys inside images, or GPU allocation for an idle monitoring service is required.

## 5 Workload assumptions and operational targets

The initial live validation scope is two to four allocated nodes with one GPU per node, sampled at approximately 0.5 seconds. At four nodes, this is about eight sample rows per second, forty rows per five-second batch, and 691,200 rows per continuous day. These are calculated planning figures, not measured capacity. IB port observations are node-level and must not be counted once per GPU in network totals.

| Setting or target | Initial proposal |
| --- | --- |
| Batch duration | 5 seconds |
| Late-arrival grace | 2 seconds, measured and adjustable |
| Required feature history | 30 seconds plus predecessor rows needed for changes |
| Publisher HTTP timeout | 10 seconds |
| Retry backoff | Exponential with jitter, capped at 60 seconds; honor bounded `Retry-After` |
| Dashboard refresh | 5 seconds |
| Stale measurement threshold | 15 seconds while a job is expected to run |
| Measurement-to-dashboard latency | Target p95 below 15 seconds under the initial workload |
| Ingestion acknowledgement | Target p95 below 1 second at expected batch size |
| Processing capacity | Sustain at least twice the expected live rate on the selected host |
| Monitoring overhead | Measure against matched training; target under 5 percent slowdown |

Latency targets apply under healthy network/service conditions. Incident confirmation also depends on evidence arriving. If a Free Tier-eligible host cannot meet measured memory and latency needs, run the full stack locally until an approved temporary demo upgrade is available.

## 6 Collection and batch lifecycle

Each experiment has a manifest containing cluster ID, Slurm job ID, stable run UUID, expected nodes and GPUs, code revision, workload parameters, timestamp convention, counter units, and workload/session start information. Restarted collectors and producers receive explicit session identities; restarting only the publisher must preserve batch identities.

The batch producer tracks committed byte offsets and row progress per input file, accepts only complete CSV records, and detects file truncation or replacement. Persist progress and stable sequence allocation. Reconcile a crash between publishing a batch file and updating its checkpoint before creating a new sequence. Prefer immutable per-node source batches if a shared reader cannot safely coordinate growing files; keep this decision contained in the batching change.

Use half-open time windows `[start, end)` anchored to the persisted run start. The expected-node manifest and a bounded grace period govern batch closure. A missing node cannot hold all other nodes indefinitely: close the batch with explicit missing-source status, then treat tardy measurements as historical corrections with their own identity and target window. Never silently rewrite an acknowledged batch.

Write JSON to a temporary file in the spool filesystem, close and synchronize it as supported, and atomically rename it to its completed name. The publisher ignores temporary files. Verify rename/visibility behavior on the actual shared filesystem. Stop collectors, drain complete rows, flush the final partial window with `final=true`, and write a completion marker before stopping the producer. Slurm timeout/cancellation paths need a bounded cleanup allowance; abrupt termination remains recoverable through replay and checkpoints.

## 7 Data contract and identity

Version the public ingestion contract independently of Python implementation details. Keep a legacy `health-v1` replay adapter; introduce `telemetry-v1` for operational ingestion. Unknown major schemas are rejected. Local predictions are optional debug artifacts and never override external operational results.

Required envelope fields are `schema_version`, `cluster_id`, `job_id`, `run_id`, `producer_id`, `producer_session_id`, `batch_sequence`, `window_start`, `window_end`, `created_at`, `final`, `expected_sources`, `source_status`, and `samples`. Include model-independent measurement quality. Times are UTC Unix epoch seconds on the wire, retained with sufficient source precision; display timezones are a presentation concern.

Each sample retains a stable `sample_id`, collector session and sequence, `timestamp`, `node_id`, `gpu_index`, `polling_interval_actual`, and the existing GPU/IB features. Retain `ddp_step_time_ms` plus the completed-step observation timestamp, or carry a separate typed step-observation collection for causal server-side alignment. Do not discard the original step timestamp after joining. Optional newer fields must not be silently interpreted by an older model.

Implemented extension: `telemetry-v2` adds observed device context, and `training-progress-v1` carries distinct completed-step events through the same authenticated receipt protocol using an independent producer. Progress is indexed separately from poller observations and selected by its original completion time. See the [current contracts](contracts.md) for identity, quality, measurement limits and compatibility; corrected model features and phase attribution remain separate work.

Batch identity is the tuple `(cluster_id, run_id, producer_id, producer_session_id, batch_sequence)`. Sample identity includes collector session, node, GPU, and collector sample sequence. Job IDs alone are insufficient because they can recur across clusters and time. Legacy imports use a documented deterministic sample identity without rounding source timestamps.

Compute a semantic payload hash after strict validation and canonical JSON serialization, excluding transport-generated fields. A retry with the same identity and content is accepted as a duplicate; the same identity with different content returns a conflict. Reject duplicate JSON object keys, non-finite numbers, invalid time ranges, unsupported schemas, and oversized requests. Missing measurements are `null` with quality reasons, never invented zeroes.

Initial API limits are 1 MiB of uncompressed request data and 2,000 samples per batch, configurable after profiling. The producer splits oversized windows into independently identified parts. Keep native IB units documented and unchanged for existing model features; any conversion shown in charts must be verified and separate from model inputs.

## 8 Ingestion API and durable processing

| Endpoint | Behavior |
| --- | --- |
| `POST /api/v1/batches` | Authenticate publisher, validate batch, commit payload and pending-processing state |
| `GET /api/v1/runs` | List authorized runs with lifecycle and freshness |
| `GET /api/v1/runs/{run_id}/telemetry` | Bounded time/node/GPU query with downsampling and cursor pagination |
| `GET /api/v1/runs/{run_id}/predictions` | Versioned predictions and quality indicators |
| `GET /api/v1/runs/{run_id}/incidents` | Incident timeline, evidence, and transitions |
| `GET /api/v1/status` | Publisher freshness, source freshness, processing lag, and backlog |
| `GET /health/live` and `/health/ready` | Process health and dependency readiness with minimal public detail |

Return `202` for a newly persisted batch and `200` for an identical prior batch, including stable identity, content hash, receipt time, and `persisted=true`. The publisher validates the receipt against its batch before recording acknowledgement. Processing completion is independent of delivery acknowledgement. Return `409` for identity conflicts, `413` for oversized bodies, and appropriate authentication, validation, throttling, or dependency errors.

The ingestion transaction inserts an immutable batch and its pending state. It performs no inference or external notification. A duplicate cannot create a second pending task. If PostgreSQL is unavailable, return a retryable failure and leave the publisher's file pending.

The worker claims pending work in a short transaction and records a lease, attempt count, and fencing token. Perform model computation outside the claim transaction. Commit derived samples, predictions, incident transitions, notification intents, and processing completion atomically only if the lease token is still current. Expired claims can be retried; unique constraints make crash/retry behavior safe. Poison batches become visible failed work after bounded attempts, with an explicit retry command after correction.

Start with one worker and serialize processing for each run. A future second worker must claim run streams, rather than independently process adjacent batches with `SKIP LOCKED`. Process sequence gaps after a bounded wait by resetting continuity and flagging the gap. Late historical corrections trigger versioned historical recomputation; they do not generate retroactive live pages or silently modify earlier notifications. Initial implementation must support this policy before advertising out-of-order recovery.

SQS would still require idempotent consumers because standard delivery can repeat messages. If introduced later, publish queue messages through a transactional outbox and preserve PostgreSQL as the source of truth. See [SQS delivery semantics](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/standard-queues-at-least-once-delivery.html).

## 9 Publisher recovery and storage limits

Use a standard-library HTTPS client initially, with certificate verification enabled and token files outside the repository. Persist acknowledgements in a small local SQLite ledger keyed by batch identity and hash; this is operational spool state, not the telemetry database. Containerized publisher instances mount the spool and ledger persistently. Enforce one active publisher per spool.

Retry network failures, timeouts, `408`, `429`, and retryable server failures. The live rolling gateway surfaces delivery/authentication errors and backs off up to 60 seconds while collection/expiry continue. Standalone publisher authentication behavior remains unchanged. Malformed/conflicting payload quarantine and fair multi-run scheduling remain planned.

Implemented November 30 (awaiting commit): opt-in live gateway retains at most one hour of outbound observations and a combined 256 MiB of batch payloads/SQLite state at maintenance passes. Measurement age and local enqueue age both apply. Durable retirement deletes acknowledged journal records/files, preserves cursors and next sequence, and completes interrupted cleanup on restart. Capacity evicts oldest pending data; persisted batch/record loss counts and timestamp bounds appear in local `spool-status.json`. Loss yields exit 75 at completion. Existing API/worker gap and warmup rules withhold unsupported health; a dedicated server loss-report contract remains planned. Standalone archival/replay CLIs preserve their inputs.

This outbound limit excludes server storage and bounded transient SQLite/read/HTTP overhead. December 1 follow-up adds opt-in managed raw segments (4 MiB or 60 seconds each, at most 16 per stream) and three 1 MiB child-log files. The gateway removes only fully journaled sealed/completed segments; a raw quota/free-space failure stops the job rather than delete unread records. Standalone historical archives and completed run directories remain outside the bound. Measure payload rate and site quota, and qualify sustained outages/overhead; short-run tests are not multi-day validation. Always-on collection outside authorized Slurm allocations requires administrator/site support. See [the operational runbook](hpc-demo.md).

## 10 PostgreSQL schema and retention

| Table or logical entity | Key data and constraints |
| --- | --- |
| `runs` | Run identity, cluster/job metadata, expected sources, lifecycle, script revision |
| `batches` | Unique batch tuple, semantic hash, JSONB payload, receipt time, processing state/lease |
| `telemetry_samples` | Stable sample ID, run/node/GPU/time, typed GPU/IB values, quality, source batch |
| `step_observations` | Run/rank/node scope, step sequence, completed-step time and duration |
| `model_versions` | Artifact checksum, feature version, dependency lock, thresholds, evaluation reference |
| `predictions` | Unique sample/model/feature revision, class probabilities, eligibility, computation time |
| `incidents` | Run/node scope, candidate/confirmation/recovery times, current status, evidence |
| `incident_transitions` | Append-only state transitions, triggering sample IDs, rule version |
| `processing_checkpoints` | Per-run ordered progress, feature/model revision, continuity and recovery state |
| `notification_outbox` | Unique incident-transition/channel intent, attempts, delivery status |
| `publisher_credentials` | Token identifier/hash, scope, rotation/revocation metadata |

Index telemetry by `(run_id, node_id, gpu_index, measured_at)` and incidents by run/status/start time. Keep query windows bounded and return downsampled series for long charts. Do not create indexes on every numeric metric or add partitioning before measuring.

Proposed retention is seven days for raw batches and detailed samples, thirty days for predictions, and ninety days for incidents and selected evidence. Never expire unprocessed batches. Retain model manifests and chosen evaluation/demo runs explicitly. Preserve a small batch-identity/hash receipt after raw expiry so a delayed retry cannot become a new batch; retain receipts for the run lifetime plus at least ninety days. Historical detailed charts expire according to retention even when incident summaries remain.

Apply cleanup in small batches, respect foreign-key/evidence retention, and monitor table/index size. The seven-day horizon at the stated continuous workload is roughly 4.84 million sample rows before predictions or JSON duplication. Measure disk and memory before promising this retention on an eligible instance; shorten ordinary-run retention or approve capacity before adding TimescaleDB, Cassandra, or DynamoDB.

## 11 Feature and model correctness

Extract one shared feature implementation used by training, replay, and the external worker. Group per-GPU features by run/node/GPU/collector session and keep node-port counters at their actual scope. The existing artifact is validated primarily for the one-GPU-per-node experiments; accepting multi-GPU measurements does not establish model validity for those workloads.

Align step times backward to the most recent completed observation within a specified tolerance. Persist observation time and missingness. Preserve at least the prior 30 seconds and a predecessor for change calculations. Verify time-window boundaries under jitter and gaps; a shifted value with an unshifted timestamp must not accidentally extend history across long gaps.

Audit saturated/reset counters, overflow assumptions, and permission errors. A saturated counter is unavailable evidence, rather than a measured zero. Keep meaningful raw observations for diagnosis. Missing features must pass an explicit model eligibility policy before any imputer runs: imputation is not proof that a prediction is trustworthy.

The model bundle includes the trusted joblib artifact, SHA-256 checksum, feature schema/semantics, threshold, training revision, and dependency lock. The verified baseline used Python 3.11, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.7.2, and joblib 1.5.2. Lock all transitive dependencies during implementation. Do not load user-uploaded serialized models.

First reproduce legacy predictions. Correct future-looking joins, grouping, or history semantics under a new feature version, retrain and evaluate a candidate model, and compare it with the legacy baseline. Do not serve a model trained on old semantics with silently corrected feature scales or definitions. Keep the previous bundle available for explicit rollback.

Repair evaluation grouping so every node from one actual job stays in the same fold. Tune thresholds on training/validation runs and reserve untouched jobs for final evaluation. Ground-truth pause/stress markers belong only to evaluation. The five marker-empty Label 2 directories remain excluded; Label 5 is outside the operational classifier until its invalid rows and labeling are repaired.

## 12 Incidents and data quality

Keep classification (`healthy`, `allreduce_pause`, `ib_contention`) separate from data status (`warming_up`, `fresh`, `stale`, `missing`, `unsupported`, `ended`) and incident state. No telemetry means unknown/stale, never healthy.

Proposed initial contention policy requires three consecutive eligible contention samples from the same node/run, no intervening other class, and no timestamp gap above 1.5 seconds. Confirm only when the third observation arrives. Store the earlier candidate start separately from `confirmed_at`. These settings are provisional and must be evaluated against new runs.

Resolve a confirmed incident after six consecutive eligible healthy samples. A pause breaks candidate or recovery streaks but is informational; it does not automatically prove recovery from a confirmed contention incident. Missing data interrupts evidence continuity, preserves any unresolved incident, and adds stale status. Job completion closes monitoring with a reason; it does not invent healthy recovery. Use stable incident IDs across worker restarts.

Implemented local first version (December 1): persisted incident confirmation/recovery times and IDs drive a selected-run alert banner and explicit opt-in browser notifications. It polls independently of chart filters using server time, suppresses replay/old/future evidence, treats initial load as a baseline, and retains bounded seen-phase keys locally. Browser delivery requires an open tab and OS/browser permission; it is best-effort and has no server delivery guarantee. The existing durable incident history is the inbox; email/webhook routing and a server notification outbox remain future work. Actual saved-model/incident end-to-end proof and controlled browser tests cover this core slice; independent alert accuracy remains unqualified.

Generate one in-application notification intent for each confirmation and resolution transition. Reprocessing may create a historical revision, with lineage, but cannot resend the same live intent. If an external webhook/email channel is added, document that retries can duplicate messages unless the provider supports an idempotency key; preserve a stable notification ID.

## 13 Dashboard design

Extend Streamlit with a clear switch between Live monitoring and Recorded experiments. The live overview shows selected runs, running/ended state, source freshness, delivery backlog, inference lag, and open incidents. It must distinguish a healthy classification from a disconnected collector.

The run detail view provides node/GPU filters; linked GPU utilization, GPU memory, IB transmit-wait, packet/data activity, and completed-step charts; prediction probabilities; and an incident timeline. Every incident opens an evidence view with measured changes, source quality, model/rule versions, confirmation, recovery, and relevant missingness. Show original measurement time separately from receipt/processing time.

The recorded view preserves existing label comparison, adds recursive experiment discovery, and keeps ground-truth overlays visibly separate from predictions. Source data from query APIs for operational views. Use bounded refresh-aware caching; static cache entries must not freeze live charts. Empty, loading, stale, failed, and unsupported states receive deliberate presentation. Avoid claiming byte rates until counter units are verified.

## 14 Container and repository layout

```text
docs/                     architecture, backlog, contracts, operations, evaluation
src/                      existing Slurm and workload entry points during migration
lens/
  contracts/              validated wire contracts and legacy adapters
  collection/             incremental readers and batch lifecycle
  publishing/             HTTPS delivery and local ledger
  storage/                database access and repositories
  api/                    ingestion, queries, authentication, health
  processing/             durable worker and run ordering
  features/               shared causal feature transformations
  incidents/              state transitions and notification intents
model/                    existing training entry points and trusted model bundles
migrations/               Alembic revisions
tests/                    unit, PostgreSQL integration, replay, recovery fixtures
containers/               app, publisher, and optional model-training image definitions
deploy/                   Compose overlays, proxy config, backup/restore scripts
infra/terraform/          small approved AWS deployment
.github/workflows/        continuous checks and reviewed deployment workflow
```

Introduce modules only as their backlog item needs them. Existing scripts become thin compatibility entry points after behavior is covered. Keep the dashboard at its existing path initially. Do not reorganize the entire repository as a prerequisite.

Compose runs `postgres`, `api`, `worker`, `dashboard`, and `proxy`. API and worker share an application image but separate commands; the worker loads the model while the API need not. Add one-shot migration, backup/restore, test, replay, and model-training profiles. The publisher has a small image and a native Python entry point for hosts without a permitted container runtime.

Run application containers as non-root, use immutable release tags/digests, mount the model read-only, persist database/publisher state outside container layers, and set measured resource limits and health checks. Inject secrets through permission-controlled files or supported secret stores. Compose secret files are mounts, not an encrypted secret vault. See [Compose secrets](https://docs.docker.com/compose/how-tos/use-secrets/) and [FastAPI containers](https://fastapi.tiangolo.com/deployment/docker/).

Build and test an amd64 application image for the chosen AWS architecture; test multi-architecture images separately before opting for Arm. HPC containers remain conditional on site support. GPU/NCCL/IB validation is mandatory before adopting an Apptainer image; container compatibility does not prove distributed training works. See [Apptainer OCI integration](https://apptainer.org/docs/user/main/docker_and_oci.html).

## 15 AWS deployment and budget

Develop and validate the full stack locally first. The initial cloud design is one CPU EC2 instance, encrypted persistent EBS storage, a TLS reverse proxy such as Caddy, and a private S3 bucket for backups and selected artifacts. Keep PostgreSQL and internal service ports off the public network. Use an instance role with narrowly scoped bucket access; keep cloud credentials out of containers and Git.

Before Terraform apply, inspect the actual account plan, remaining credits, eligible resources, region, existing infrastructure, quotas, and approved spending limit. Produce a region-specific estimate that includes compute, volumes, snapshots, S3, public IPv4, transfer, and any DNS charges. Free Tier is account-dependent; it is not an assurance that a complete deployment costs zero. Avoid default NAT gateways, load balancers, Kubernetes, and managed database services for this small first deployment.

Do not select an instance solely because it is eligible: benchmark model-load memory, inference concurrency, PostgreSQL, and Streamlit together. Configure model thread counts explicitly. If resources do not fit, reduce demo concurrency or seek an approved temporary resize. A CPU instance is the default because this classifier does not need GPU inference.

Use separate staging/demo configuration without duplicating always-on infrastructure by default. Pin release images, run migrations once as a deployment step, verify readiness, replay a known batch, and document rollback. Restrict administrative access; expose HTTPS publicly only when needed for the publisher and reviewers. A trusted hostname/certificate route is a deployment prerequisite, with domain ownership or an alternate approved endpoint confirmed before exposure.

Take encrypted off-host database backups daily and before releases, retain seven daily copies, and test restore into an isolated database. Initial recovery objectives are up to 24 hours of data loss after complete database loss and restore within two hours, subject to a successful drill. Publisher spools may recover more but do not replace backups. This single-host design has a host failure domain and no high-availability guarantee.

Record the resource inventory and teardown procedure. Stopping compute does not automatically remove storage, snapshots, addresses, or other billed resources. Budget notifications are alerts, not a hard spending cap. See [AWS Free Tier FAQ](https://aws.amazon.com/free/free-tier-faqs/), [AWS Budgets limitations](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html), and [EBS encryption](https://docs.aws.amazon.com/ebs/latest/userguide/ebs-encryption.html).

## 16 Security and operations

Authenticate publishers with scoped, revocable random tokens over HTTPS. Store only token hashes server-side; mount tokens as files client-side. Separate publisher credentials from dashboard/read credentials. The first demo can use reverse-proxy access control for reviewers plus an internal dashboard API credential; a publisher token must never grant read/admin access. Exclude credentials and personal account identifiers from example payloads and fixtures.

Use strict body limits, bounded time-range queries, rate limits, parameterized database access, restricted model provenance, and read-only dashboard database access through the API. Log batch IDs and error reasons without logging tokens or entire telemetry payloads. Dependency and image checks run in CI; triage findings by actual reachability and fix relevant critical/high issues before exposure.

Operational signals include received/duplicate/rejected batches, acknowledgement latency, oldest unprocessed age, processing failures/retries, source measurement age, sequence gaps, publisher pending bytes, disk usage, and database backup age. API process health, inference readiness, and actual data freshness are distinct. Start with structured JSON logs and a status endpoint/dashboard; defer a separate Prometheus/Grafana stack until operations need it.

## 17 Verification and release gates

| Layer | Required verification |
| --- | --- |
| Contracts | Strict validation, identities, canonical hash, unknown schemas, size limits, nulls |
| Collection | Partial CSV records, late/missing nodes, multiple GPUs, truncation, restart, final flush, disk limits |
| Publisher and API | Accepted/duplicate/conflicting receipts, timeout-after-commit, TLS/auth errors, backoff, server outage |
| PostgreSQL | Migrations on real PostgreSQL, atomic receipt, uniqueness, claim expiry/fencing, cleanup, restore |
| Features | No future observations, run isolation, jitter/gaps, insufficient history, raw unit preservation |
| Model | Legacy baseline reproduction, corrected-feature candidate evaluation, bundle compatibility |
| Incidents | Alternating classes, confirmation time, healthy recovery, pauses, gaps, job end, restart/replay |
| UI | Live refresh, empty/stale states, filtered charts, recorded nested experiments, incident evidence |
| Deployment | Compose startup, migration failure, worker restart, clean-volume restore, TLS, release rollback |

Use unit tests for temporal/state logic and PostgreSQL integration tests for database behavior; SQLite cannot stand in for PostgreSQL locking. Replay the healthy, pause, and contention datasets through the public API. Add failure scenarios that lose acknowledgements, repeat/reorder batches, stop the database, kill a worker after computation, and delay a node.

CI runs formatting/linting, relevant type checks, unit and PostgreSQL integration tests, container builds/smoke checks, and dependency/image checks. Use small de-identified fixtures for routine checks; full datasets and fresh HPC evaluations run as explicit validation jobs. Do not require GPU access or cloud credentials for ordinary CI.

Final evidence includes per-class precision/recall, incident-level detection, false contention alerts per healthy training hour, detection/recovery delay, p50/p95 pipeline latency, overhead, outage recovery, and model limitations. Set numeric event-quality acceptance with Saim after reviewing independent runs; do not invent generalization guarantees from the existing offline scores.

### Required Label 2 demonstration

Provide a repeatable healthy → Label 2 contention → healthy recovery scenario using recorded telemetry from verified stress-marked experiments. Send it through the same authenticated ingestion, durable inbox, feature processing, saved model, prediction storage and incident rules as live measurements. Expected scenario labels are evaluation metadata, never model inputs or forced predictions. Qualify the selected recording against the pinned model/feature bundle and report its observed results; a successful demonstration is not evidence of held-out accuracy.

Expose Start, Pause/Resume, Stop and Reset demo controls, with a visible Demo label and separate run/scenario provenance. Use replay mode and an explicit playback clock so original measurement/step timing and sample spacing remain coherent. Reset creates a new run identity and retains prior evidence. Ordinary replay continues to suppress live notifications; this scenario may surface clearly marked demo incidents and in-application demo alerts through the same incident logic, isolated from production notification routes and remediation. No actual network stress or GPU allocation is required for the recorded-data demonstration.

Prepare the model and preceding healthy history before marking the scenario ready. On the contention transition, classification should occur when the next batch is processed, with alert confirmation governed by consecutive eligible evidence. Display event time, receipt time, inference time and confirmation time, and measure actual latency against the existing pipeline targets. Do not promise zero-delay classification or wait for a five-/ten-minute display window to finish. Accept only a scenario that demonstrates actual model probabilities, contention confirmation and recovery; include stop/restart and duplicate-delivery checks.

## 18 Delivery and approval

The backlog divides work into changes with one observable purpose and a meaningful validation gate. Prepare tested increments, then obtain the user's explicit approval before each Git commit. Approval of a plan, implementation task, or earlier commit does not authorize another commit. Present the concrete changes, validation results, and proposed message before requesting approval. Use concise, factual messages that describe the actual change; avoid promotional language, generic filler, and unsolicited AI attribution. Stage only task-owned files, preserve user materials under `tmp/`, and avoid committing datasets, generated batches, secrets, or local environments. Pushing, merging, and spending on infrastructure require their own applicable authorization.

Target sequence: November 30 to December 1 for reproducibility and ingestion, December 2 for reliable delivery and an initial cloud route, December 3 for a dashboard/architecture snapshot, December 4 to 5 for inference, incident validation, and deployment, and December 6 for failure drills and recording freeze. December 7 deliverables and the December 11 expo leave little room for new infrastructure. These are planning targets dependent on missing HPC files, access, and approved cloud resources.

User preferences already confirmed: extend Streamlit; use AWS Free Tier/credits where feasible; consider a demo upgrade if necessary; containerize workflows where practical; obtain explicit approval before every commit and use clear, factual messages. The user authorized implementation of this architecture on November 30. Later provisioning still needs the actual account, region, endpoint/hostname, and a concrete allowed spending limit. Cluster integration needs the missing workload and an approved publisher execution location. These inputs do not block local contracts, database, replay, or UI development.
