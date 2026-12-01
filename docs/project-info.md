# Project information and handoff

Last updated: **November 30, 2026**, America/Los_Angeles. Branch at this checkpoint: `feat/hpc-demo-delivery`. This is the current handoff for continuing on another machine or with another assistant. Read it first, then inspect `git status` and recent commits: running services and local data may have changed since this checkpoint.

## Purpose and current result

Self-Healing AI Infrastructure (LENS) is the SJSU CMPE 295 project for diagnosing distributed GPU training problems using GPU, InfiniBand and training-step telemetry. Prioritize cluster operators/platform engineers and developers investigating slow jobs. The intended minimum is lightweight collection across authorized nodes, five-second HTTPS batches, bounded outage storage, server-side saved-model processing, real-time investigation and confirmed alerts. Automatic remediation follows monitoring and alerting.

**Working today:** finite Slurm capture → restart-safe batching/publishing → authenticated FastAPI → PostgreSQL inbox → saved-model worker → versioned predictions → React investigation console with per-source health tracks, persisted incident lifecycle, audit history and acknowledgement. Streamlit remains available for raw/recorded exploration. This is an experimental local demo, not a production-ready cluster-wide monitoring service. Durable incidents and an operator-only acknowledgement workflow now form the in-app alert inbox; external notification delivery and controlled demo playback remain pending.

## Architecture and component map

```text
Allocated Slurm nodes
  src/telemetry_poller.py -> CSV GPU/IB measurements
  src/ddp_workload.py + src/training_progress.py -> opt-in completed-step JSONL
       | shared run files
Finite login-node gateway: scripts/run_demo_gateway.py
  lens/collection.py + lens/progress_collection.py -> five-second JSON + SQLite journals
  lens/publisher.py -> HTTPS, validated durable receipts + SQLite acknowledgements
       | optional API-only Cloudflare Quick Tunnel
FastAPI: lens/api/ -> atomic raw batches and indexed telemetry/progress in PostgreSQL
       | durable batch inbox with fenced, run-scoped leases
Worker: lens/worker.py + lens/storage/worker.py + lens/inference.py
       -> verified model, bounded temporal context, persisted prediction/eligibility records
Incident worker: lens/incident_worker.py + lens/storage/incidents.py
       -> cursor-checkpointed incidents, ordered events, saved 5/10-minute context
       | reader-scoped API
Next.js/React: console/ -> telemetry, completed-step charts, ML classifications, health/detections
Streamlit: dashboard_app.py -> raw measurements and recorded experiment explorer
```

| Area | Main sources and behavior |
| --- | --- |
| Contracts | `lens/contracts/`: telemetry-v1/v2, training-progress-v1; strict validation and immutable identities |
| Collection | `lens/collection.py`, `lens/progress_collection.py`: incremental complete-line reads, durable cursors/outboxes, restart reconciliation |
| Delivery | `lens/publisher.py`: bounded HTTP requests, retries/backoff, receipt verification, restart-safe acknowledgements |
| Storage | `lens/storage/`, `migrations/`: PostgreSQL raw batches, indexed samples/steps, models, predictions, incidents and audit history |
| Queries | `lens/api/queries.py`: runs, telemetry, series, investigation, predictions, health, incidents; scoped reader queries and operator-only acknowledgement |
| Model | `lens/inference.py`, `model/serving-manifest.json`: trusted bundle verification and input eligibility |
| Console | `console/app/`: aligned source charts, node/GPU inventory, per-rank steps, ML output and detection evidence |
| Containers | `compose.yaml`, `containers/`: API, migration job, worker, console, Streamlit, private PostgreSQL |
| Temporary ingress | `compose.demo.yaml`: approved API-only Quick Tunnel; neither UI nor database is publicly exposed |

PostgreSQL currently acts as both storage and the durable work queue. No Kafka, Redis, SQS, Cassandra or DynamoDB dependency is required. This isolates model computation from HTTP requests, but all incoming data still writes to PostgreSQL. Server retention/partitioning, overload measurement and a separate broker remain future scaling decisions. AWS has not been deployed; use a small/free-tier-oriented footprint when deployment is approved.

## Implemented features and boundaries

1. Locked Python development environment, versioned contracts, legacy conversion and model regression fixtures.
2. Atomic authenticated ingestion, semantic deduplication/conflict rejection, explicit migrations and scoped bounded reads. Separate hashed publisher/reader credentials; reader secrets remain server-side.
3. Finite two-node HPC demo, HTTPS forwarding, durable CSV cursors/outboxes and publisher acknowledgements. SQLite uses login-node local disk, never active NFS state.
4. GPU identity/model/capacity via telemetry-v2. Historical missing identity/capacity remains unknown; utilization is kernel activity, not useful compute efficiency or MFU.
5. Distinct completed DDP steps with training-session/rank identities, explicit GPU completion timing, warmup exclusion and clock-discontinuity quality flags. Legacy running averages are not presented as causal instantaneous steps.
6. Durable asynchronous inference: one leased batch/run at a time, parallel work across runs, fenced completion, bounded retries and idempotent predictions. Schema upgrade/downgrade/rebuild and restart behavior have integration coverage.
7. React classification panel: whole-window class/eligibility counts, newest 20 outputs, model scores/version, queue state and measurement/processing timestamps. Explicit refresh and node/time filters apply.
8. Model health tracks, detection summary, exact observed abnormal periods shaded on GPU/network/completed-step charts, source/time drill-down and recovery evidence. Historical data is labeled recorded; missing data is never healthy.
9. Persistent incident worker with stable IDs, atomic checkpoints/state/events, suspected → confirmed → recovered lifecycle, stale/dismissed evidence, saved 5/10-minute model context and an in-app incident inbox. Acknowledgement requires a separate operator credential, records review without resolving health, and is idempotent. This is experimental local functionality; no external notifications or remediation.

### Model and detection semantics

- Database head: **`0006_incident_lifecycle`**. Apply migrations explicitly; API startup does not create/upgrade schema.
- Active model: **`health-rf-eb9d4be-4e9f5ca0`**, from upstream retrained revision `eb9d4be`; 53 features, healthy / allreduce_pause / ib_contention classes.
- Active feature policy: `legacy-health-v1-contiguous-v1`; experimental stage. `model/serving-manifest.json` pins hashes, feature order, runtime and AllReduce threshold **0.39840732939756723**. Original `model/baseline-manifest.json` is retained unchanged as historical evidence. The active integrity test checks the serving manifest; old documentation test failures refer to earlier checkpoints.
- Runtime: Python 3.11, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.7.2, joblib 1.5.2; `uv.lock` pins dependencies.
- Inference requires valid critical inputs and **30 seconds of contiguous history**, maximum 1.5s gaps and bounded context (5,000 rows). Missing inputs produce warming-up/unavailable/unsupported status, not imputed health. Late data behind a checkpoint is marked for historical recomputation.
- Live completed steps join backward only with unambiguous single-GPU/single-declared-rank placement and freshness ≤1.5s. Multi-GPU-per-node model serving is unsupported. Legacy replay step proxies are explicitly marked. These adapters have compatibility tests, not independent production alert validation.
- Health API policy **`sustained-v1`**: ≥5s and ≥3 consecutive same-state abnormal observations within one source/collector session. Gaps >1.5s, unknown outputs, duplicate times, state changes and session changes break continuity. Recovery requires the immediately following contiguous healthy segment to last ≥5s. Terminal recent live evidence becomes “Recovery not observed” after ten seconds without new evidence.
- Detections are **read-time projections of the selected window**, not durable incidents. Narrowing a window can shorten/remove one. At most 2,000 source/time cells, up to 120 cells/source, and the latest 100 detections are returned with total/truncation metadata. Mixed cells prioritize abnormal presence and expose counts; color does not establish continuous duration. Chart bands show those returned sustained detections across selected sources.
- Incident policy **`incident-v1`** independently persists source lifecycle across chart windows. Suspicions confirm after ≥5s/≥3 contiguous abnormal outputs; recovery confirms after ≥5s healthy. Short healthy interruptions remain one confirmed incident. Gaps/unknowns/session changes cannot recover it. Ten seconds of silence marks confirmed evidence stale; delayed measurement-contiguous evidence can recover it. Late inputs do not rewrite history. Cursor, state and audit changes commit together in 500-output chunks; a restarted worker resumes from its checkpoint. Unresolved incidents remain visible beyond the selected window; recovered/dismissed ones follow it. Acknowledgement is independent, scoped, operator-only and audited.
- Five/ten-minute context contains past model output counts, withholding statuses and observed span at confirmation/recovery, constrained to source/session/model and a prediction snapshot. It is not a full independent causal baseline or measured job impact; short recordings are explicitly partial.
- Probabilities are model scores, not calibrated reliability. External notifications and automatic actions are disabled. Model input compatibility and a convincing recording do not establish alert accuracy or training root cause.

## Verified data and latest checks

These database runs existed on the development laptop at this checkpoint; cloning Git does not copy the application database.

| Run | Verified evidence |
| --- | --- |
| `label2_extensive_90538` | 1,440 replay measurements, 72 batches, g2/g7. Actual saved-model outputs: **826 healthy + 480 IB contention**, 120 warming up, 14 unavailable. Two sustained source detections, each 240 observations over 119.5s, followed by observed recovery; two persisted recovered incidents and six audit events. Legacy step proxy; historical, not a live incident. |
| `hpc-demo-177015` | Fresh completed Slurm capture: 558 telemetry samples, 1,852 distinct completed steps (926/rank, g2/g4), 10 warmup, 1,842 eligible steps; steady pooled P95 ≈92.1ms. 222 eligible predictions healthy, 120 warming up, 216 unavailable. Two P100 identities recorded. Allocation completed and released. |
| `hpc-demo-176952` | Earlier real two-node capture, 556 measurements; no completed-step evidence. |
| `hpc-demo-176952-capacity-replay` | Explicit replay of that capture, 556 measurements; 12GiB reported capacity, 16.6% peak matched memory, unknown device model/UUID. Not additional live collection. |
| `local-api-smoke` | One sample; warming up, not a healthy conclusion. |

Latest validation: **170 Python tests passed** against disposable PostgreSQL, **14 browser tests passed** against the production console using isolated Brave with one worker; Ruff, formatting, TypeScript and API/console image builds passed. Visual review confirmed real contention tracks/bands, issue drill-down and mobile layout without page overflow or JavaScript errors. The inference checkpoint persisted 3,111 prediction/eligibility records; incident backfill retained them and produced two incidents/six events across five run/model cursors. Incident identity, evidence, events and checkpoints are checked across restart. This is functional verification, not a scale/overhead benchmark or fresh all-cluster evaluation.

Ignored local artifacts: `spool/inference-review/`, `spool/health-review/`, `spool/incident-review/`, `spool/hpc-demo-177015/`. The historical Label 2 CSVs are tracked under `data/Label2/label2_extensive_90538/`; model fixtures are tracked under `tests/fixtures/`. Docker build contexts deliberately exclude raw `data/` and private artifacts.

## Start on another machine

1. Obtain the committed branch through an approved Git transfer, clone/fetch it, and check out the intended commit. Inspect `git status` before editing. Read root `AGENTS.md`, this file and any applicable subdirectory instructions. A local commit is not available remotely until an authorized push or other transfer occurs.
2. Install Docker/Compose, Python 3.11 and uv. Native console work additionally needs Node/npm; the container build uses pinned Node 24. Match runtime versions when loading the saved model.
3. Create a **new empty local stack**, or restore a private database backup together with its matching existing secrets. Do not generate replacement credentials over an existing database volume. For upgrades follow [migration and backup instructions](monitoring.md#upgrade-an-existing-local-stack).

For a new empty stack, from the repository root:

```bash
uv sync --locked --extra inference --extra api --extra dashboard
uv run --locked --extra api lens-admin init-local-secrets
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion up --build -d --wait api
# Create a reader for the SAME cluster ID that future uploads will use.
docker compose -p lens-local-ingestion run --rm --no-deps \
  --volume "$PWD/secrets:/output" api lens-admin create-reader \
  --name "local console" --cluster-id sjsu --token-file /output/reader_token
docker compose -p lens-local-ingestion --profile worker --profile console \
  up --build -d --wait api worker incidents console
```

The API is <http://127.0.0.1:8000>, readiness `/health/ready`, interactive docs `/docs`; console <http://127.0.0.1:3000>. The optional `dashboard` profile serves Streamlit on <http://127.0.0.1:8501>. PostgreSQL has no published host port. Services run without root; inference has configured limits of one CPU/768MiB, incident processing 0.5CPU/192MiB. For optional acknowledgement, provision a separate operator credential and use `compose.operator.yaml` as described in the [incident runbook](ingestion.md#durable-incidents-and-local-acknowledgement); normal read-only startup does not require it. On another machine localhost refers to that machine, not the original laptop.

A fresh database is empty. Provision a separate publisher via [ingestion setup](ingestion.md#create-a-publisher-credential), then follow the [recorded replay](development.md#legacy-batch-conversion) or [finite HPC demo](hpc-demo.md) runbooks. `make replay-baseline` checks/converts recorded data in temporary storage; it does **not** restore database runs. Cluster IDs must match credentials. Do not label replay data live, fabricate missing measurements or force classifier outputs.

Do not start public ingress automatically on another machine. If a temporary tunnel is authorized, use `compose.demo.yaml` and follow [the tunnel runbook](hpc-demo.md#start-local-services-and-the-tunnel); the hostname can change. Keep normal TLS verification and credentials out of redirects. Never expose PostgreSQL or the unauthenticated local UI publicly. Existing authorization was for the development demo; re-check its scope before changing exposure or services.

### What must be transferred separately

- **Database:** use a private PostgreSQL logical backup and a matching restore procedure. The named application volume is machine-local. A backup on the old laptop's temporary filesystem is not an off-machine backup.
- **Secrets:** `secrets/` is Git-ignored; provision credentials anew for a new DB, or securely transfer matching credentials for a restored DB. Never paste them into chat/docs, commits, shell command arguments or logs. Keep private files mode 0600.
- **New recordings:** recent HPC raw archives, screenshots, replay outputs and SQLite state under ignored `spool/` do not travel with Git. Transfer only required evidence privately and document provenance.
- **Sessions:** SSH authentication, SSH control sockets, iTerm tabs, Docker processes, browser sessions and Quick Tunnel hostnames do not survive a machine change. Reconnect normally; the user enters passwords themselves.
- **HPC state:** obtain the current private deployment root from local ignored configuration/site context; do not assume an old uploaded directory has current code. Never run active SQLite on the shared NFS home. Do not launch allocations or stress workloads merely to resume documentation work.

Do not remove the application's database volume or existing secrets as cleanup. Stop the application with `docker compose -p lens-local-ingestion down` (without `-v`); include the tunnel override when stopping that service. Do not use `--remove-orphans` while relying on the separately defined tunnel.

## Checks before completing another feature

```bash
make check
make integration
# Removes ONLY the disposable tmpfs test stack; never the application volume.
docker compose -p lens-ingestion-test -f compose.test.yaml down
cd console
npm ci
npm run typecheck
npm run format:check
npm run build
# Install Playwright's browser first if needed: npx playwright install chromium
npm run test:e2e -- --workers=1
```

Database tests otherwise skip without an explicitly disposable `LENS_TEST_DATABASE_URL` ending in `_test`. `make integration` uses the isolated `lens-ingestion-test` project and tmpfs database. For a compatible preinstalled Chromium browser, set `PLAYWRIGHT_EXECUTABLE_PATH`; the verified macOS path was `/Applications/Brave Browser.app/Contents/MacOS/Brave Browser`. Browser tests use controlled fixtures; inspect a real recorded capture separately after UI changes. Run the relevant subset for a small change rather than repeating unrelated expensive checks. Record skipped or failed checks honestly.

## Required next work

1. **Controlled Label 2 demo:** qualify real healthy → contention → recovery recording through the same ingestion/worker/incident path. Add Start/Pause/Resume/Stop/Reset, unique demo runs, visible Demo labeling, original-time playback and healthy-history priming. Measure trigger-to-prediction/confirmation latency. Never force model labels or require real cluster stress. Current recorded evidence view is not this controlled demo.
2. **Bounded long-running HPC collection:** explicit byte AND age bounds, keep recent data, promptly remove acknowledged payloads, drop oldest unsent records with visible gap/drop counts when necessary. Current finite producers guard state/spool around 256MiB and stop on budget; the publisher retains input files. Continuous rolling retention is not implemented.
3. **Authorized coverage:** collect from every GPU in the authorized allocation, test overhead, restarts and multi-source fairness. Current demos allocate two nodes; always-on all-cluster coverage requires administrator/site-supported deployment. No SSH access grants permission to collect arbitrary other jobs. Multi-GPU model input mapping needs qualification before serving.
4. **Model qualification:** independently evaluate causal features, completed-step adaptation, health/pause/contention discrimination and alert metrics on held-out runs; quantify collection/recording overhead. Preserve existing compatibility fixtures and version artifacts/policies explicitly.
5. **Release and scale:** retention/rollups, storage growth/partitioning, load testing, backup/restore, CI/release gates, authentication for public UI, then approved AWS deployment. Introduce a broker/managed services only when justified by measured load and budget. External notification channels, individual user identity, incident retention/archiving and operational alert SLOs need separate implementation and validation. Remediation remains deferred.

User choices: containerize application workflows when practical; use industry practices; prioritize clear, useful investigation UX; PostgreSQL/local Compose now, AWS free-tier-oriented later with demo upgrades possible. The initial Streamlit preference was superseded by approval to improve the product UI; React is now the primary investigation console, Streamlit remains supported.

## Working agreement and continuation prompt

Every feature must update this document's current state, checks, limitations and next steps before completion. Keep detailed procedures in linked runbooks. Never commit without explicit approval for the reviewed scope; messages must describe concrete changes. No co-author, AI attribution or generated-by trailers. Split work into reviewable commits. Do not push, merge, publish or amend without authorization. Preserve unrelated `tmp/` user materials and existing private state.

Suggested continuation instruction:

> Read AGENTS.md and docs/project-info.md, inspect git status and recent commits, then implement the first unfinished item in Required next work. Preserve local state, distinguish historical detections from current alerts, update the handoff after the feature, run appropriate checks and leave changes uncommitted until I explicitly approve committing them.

## Feature history and references

- November 30: completed-step collection/storage/publishing and per-rank console evidence; last earlier checkpoint `a2d76ac`.
- November 30: saved-model verification, leased PostgreSQL inference worker and versioned predictions/read API in `d9231a9`; classification console panel in `4936f30`.
- November 30: bounded source health timelines, sustained detection/recovery evidence, aligned chart bands and node/time drill-down in `5649b73`; 164 Python/12 browser tests passing.
- November 30: durable incident lifecycle, ordered audit events, five/ten-minute model context, operator acknowledgement and incident console; 170 Python/14 browser tests passing. Committed in `fb78523` (backend) and `79604c7` (console).
- November 30: portable project handoff and repository instruction to update it after each feature. This documentation commit follows the three implementation commits above; all are local until separately pushed or transferred.

Detailed sources: [implementation plan](implementation-plan.md), [backlog](implementation-backlog.md), [product direction and Aria research](product-direction.md), [development](development.md), [ingestion and worker](ingestion.md), [contracts](contracts.md), [React console](console.md), [Streamlit and migrations](monitoring.md), [HPC demo](hpc-demo.md), [model documentation](../model/README.md). Earlier checkpoint paragraphs in detailed runbooks are history; the current summary here and current code determine present status.
