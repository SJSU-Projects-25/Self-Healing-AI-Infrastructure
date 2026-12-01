# Project information and handoff

Last updated: **December 1, 2026**, America/Los_Angeles. Branch at this checkpoint: `feat/hpc-demo-delivery`. This is the current handoff for continuing on another machine or with another assistant. Read it first, then inspect `git status` and recent commits: running services and local data may have changed since this checkpoint.

## Purpose and current result

Self-Healing AI Infrastructure (LENS) is the SJSU CMPE 295 project for diagnosing distributed GPU training problems using GPU, InfiniBand and training-step telemetry. Prioritize cluster operators/platform engineers and developers investigating slow jobs. The intended minimum is lightweight collection across authorized nodes, five-second HTTPS batches, bounded outage storage, server-side saved-model processing, real-time investigation and confirmed alerts. Automatic remediation follows monitoring and alerting.

**Working today:** allocation-scoped Slurm capture → restart-safe batching/publishing with an opt-in one-hour rolling outbound buffer → authenticated FastAPI → PostgreSQL inbox → saved-model worker → versioned predictions → React investigation console with per-source health tracks, persisted incident lifecycle, audit history and acknowledgement. Streamlit remains available for raw/recorded exploration. This is an experimental local demo, not a production-ready cluster-wide monitoring service. Durable incidents and an operator-only acknowledgement workflow now form the in-app alert inbox; the selected-run alert banner and opt-in browser notifications now complete the local monitoring loop. Server-delivered email/webhook notifications and controlled demo playback remain pending.

## Core delivery acceptance

Priority confirmed by Ashish on December 1: **get measurements → feed the saved
model → persist predictions/labels → display them → alert the user**. This local
experimental slice is functionally implemented. Deployment scale and extra demo
controls do not replace acceptance of this loop.

| Core delivery | Current result and evidence |
| --- | --- |
| Get data | Real authorized two-node Slurm collection, durable delivery and rolling storage. Smoke job `178148` delivered 558 measurements/1,740 steps; one-hour job `178150` passed its final audit: 14,396 samples/77,220 steps, zero drops, full sequence continuity and successful GPU release. |
| Feed the model | Authenticated ingestion queues work in PostgreSQL; the saved-model worker processes it outside requests with retry/fencing and versioned provenance. |
| Predict and label | Eligible observations receive the actual model's healthy/pause/contention label and scores; missing inputs retain warming-up/unavailable status. Recorded API evidence has 826 healthy and 480 contention outputs. The integration proof and actual backend acceptance run `core-acceptance-90538` consume recorded measurements and obtain 47 contention/133 healthy/60 warmup outputs plus one recovered incident, without overriding predictions. |
| Show in the UI | Source health tracks, per-observation classifications/scores, job/node/time filters and durable incident/evidence history are served by the React console. |
| Alert users | `RunAlerts` independently polls the selected run across all nodes, displays confirmed/recovered/unknown evidence, and supports explicit opt-in native browser notifications for fresh confirmation/recovery transitions. Replay, old/future evidence, duplicate polls and initial page-load incidents do not send browser alerts. |

Alert scope is **one selected run while its tab is open**, independently of chart
filters/follow-live. User choice is in-app banner plus browser notifications.
Native OS delivery requires browser/macOS permission and remains best-effort;
closed-tab push, email/webhooks, user routing and production alert-accuracy/SLO
qualification are outside this first version. See [alert use and limits](console.md#live-run-alerts).
The server still reports external delivery disabled; this feature sends browser
notifications locally from the open console using persisted incident identities.

## Architecture and component map

```text
Allocated Slurm nodes
  src/telemetry_poller.py -> CSV GPU/IB measurements (optional bounded segments)
  src/ddp_workload.py + src/training_progress.py -> opt-in completed-step JSONL (optional bounded segments)
       | shared run files
Allocation-scoped gateway: scripts/run_demo_gateway.py
  lens/collection.py + lens/progress_collection.py + lens/spool.py
       -> five-second JSON + SQLite journals, bounded live outbound retention
  lens/publisher.py -> HTTPS, validated durable receipts + SQLite acknowledgements
       | private reverse SSH forward (or separately approved API-only tunnel)
FastAPI: lens/api/ -> atomic raw batches and indexed telemetry/progress in PostgreSQL
       | durable batch inbox with fenced, run-scoped leases
Worker: lens/worker.py + lens/storage/worker.py + lens/inference.py
       -> verified model, bounded temporal context, persisted prediction/eligibility records
Incident worker: lens/incident_worker.py + lens/storage/incidents.py
       -> cursor-checkpointed incidents, ordered events, saved 5/10-minute context
       | reader-scoped API
Next.js/React: console/ -> telemetry, completed-step charts, ML classifications, health/detections
       -> selected-run in-app banner and opt-in browser confirmation/recovery alerts
Streamlit: dashboard_app.py -> raw measurements and recorded experiment explorer
```

| Area | Main sources and behavior |
| --- | --- |
| Contracts | `lens/contracts/`: telemetry-v1/v2, training-progress-v1; strict validation and immutable identities |
| Collection | `lens/collection.py`, `lens/progress_collection.py`, `lens/recording.py`: incremental complete-line reads, durable cursors/outboxes, restart reconciliation |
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
3. Finite two-node HPC demo, private SSH forwarding or HTTPS delivery, durable CSV cursors/outboxes and publisher acknowledgements. SQLite uses login-node local disk, never active NFS state.
4. GPU identity/model/capacity via telemetry-v2. Historical missing identity/capacity remains unknown; utilization is kernel activity, not useful compute efficiency or MFU.
5. Distinct completed DDP steps with training-session/rank identities, explicit GPU completion timing, warmup exclusion and clock-discontinuity quality flags. Legacy running averages are not presented as causal instantaneous steps.
6. Durable asynchronous inference: one leased batch/run at a time, parallel work across runs, fenced completion, bounded retries and idempotent predictions. Schema upgrade/downgrade/rebuild and restart behavior have integration coverage.
7. React classification panel: whole-window class/eligibility counts, newest 20 outputs, model scores/version, queue state and measurement/processing timestamps. Explicit refresh and node/time filters apply.
8. Model health tracks, detection summary, exact observed abnormal periods shaded on GPU/network/completed-step charts, source/time drill-down and recovery evidence. Historical data is labeled recorded; missing data is never healthy.
9. Persistent incident worker with stable IDs, atomic checkpoints/state/events, suspected → confirmed → recovered lifecycle, stale/dismissed evidence, saved 5/10-minute model context and an in-app incident inbox. Acknowledgement requires a separate operator credential, records review without resolving health, and is idempotent. This is experimental local functionality; no server-delivered notifications or remediation.

10. Opt-in live rolling spool: one-hour measurement/enqueue age limit and 256 MiB combined retained SQLite/payload budget; prompt acknowledged cleanup, oldest-first eviction, persistent loss counters and crash-safe retirement. Standalone archival/replay commands preserve their inputs. Poller zero-duration mode follows workload lifetime with signal/exit cleanup; gateway zero-deadline mode requires explicit rolling state. Raw archives/logs are outside the outbound bound and have a separate managed policy below. See [allocation lifetime and retention](hpc-demo.md).

11. Opt-in managed raw recording: 4 MiB/60-second numbered segments, at most 16 per stream, 64 MiB filesystem reserve checks, synced seals and cursor-based raw retirement. Session/sample sequence remains stable across CSV segments; step identities are unchanged. Raw quota or logging failure stops the owned workload rather than silently delete unread recordings. Poller/training/gateway child logs retain three 1 MiB files each with signal forwarding and preserved failure codes. Fresh demo submissions enable managed mode; standalone writers remain archival by default. Completed run directories and historical research archives are excluded. No server schema, model or wire-contract version changed.

12. Proactive selected-run alerts: independent five-second server-time polling of durable incidents, a top-level banner unaffected by chart filters, and user-triggered browser permission. Initial load is a baseline, phase identities suppress duplicate polls/reloads, and replay/old/future transitions are withheld. Stale/error/incomplete states remain explicit. No new schema, model or backend contract version was introduced. Browser preferences and the bounded last 200 phase keys are local to the browser, not a server delivery guarantee.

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
| `label2_extensive_90538` | Rebuilt from tracked recordings: 1,440 replay measurements, 72 batches; 826 healthy, 480 IB contention, 120 warming up, 14 unavailable. Two recovered persisted incidents. Historical step proxy; no restored operator acknowledgement history. |
| `recovered-hpc-demo-177015` | Replayed preserved capture: 558 measurements, 1,852 steps, 64 batches. 222 healthy predictions, 120 warming up, 216 unavailable. Original completed allocation used g2/g4; this restored run is explicitly replay. |
| `recovered-hpc-demo-176952` | Replayed preserved capture: 556 measurements, 29 batches; all model outputs unavailable because completed-step evidence is absent. |
| `hpc-demo-177516` | Fresh two-P100 g4/g5 test: 559 measurements, 1,226 steps, 51 batches. Raw CSV/JSONL counts match stored counts; 106 healthy predicted outputs, 120 warming up, 333 unavailable. Slurm COMPLETED/0:0, no queued/running allocation afterward. No outbound drops or pending batches; closed journals pass integrity checks and retain 128 KiB. |
| `hpc-demo-178147` | December 1 collector-only test: one P100 on g2, 75 seconds, poller `--duration 0`. Collector continued after submission SSH exited, then stopped cleanly on explicit SIGTERM. All 150 raw samples match API count, 16 batches completed, no drops/pending/failed work; all outputs unavailable because no training steps were recorded. Slurm COMPLETED/0:0; GPU released. Closed SQLite journals pass integrity checks. |
| `hpc-demo-178148` | Managed-recording smoke test on g2/g4: 558 telemetry samples, 1,740 steps, 67 completed batches. Live raw rotations and final cursor-based retirement succeeded, no drops/pending work, 128 KiB retained outbound state, Slurm COMPLETED/0:0. No raw segment files remained after completion. No stress injection. |
| `hpc-demo-178150` | One-hour g2/g4 collection: 14,396 samples (7,198/node) and 77,220 steps (38,610/rank), all 2,412 batches completed; zero drops/pending/failed work, contiguous identities, both GPUs released (Slurm COMPLETED/0:0). Two-minute private-route outage recovered. Actual model: 10,137 healthy predictions, 120 warming up, 4,139 unavailable; unavailable is not a healthy conclusion. Final audit/backup passed. |
| `core-acceptance-90538` | Actual backend/UI replay proof: 240 recorded measurements, 47 contention and 133 healthy labels, 60 warmup records, one confirmed then recovered incident; all 24 batches processed. No predictions were overridden. Replay alerts are correctly suppressed. |

The backend was recreated on this Mac using new private credentials, not restored from the old full database. The earlier December 1 checkpoint had **232 completed batches**, with zero pending/processing/failed. Managed-recording smoke job `178148` added 67 delivered batches; hour-long trial `178150` added 2,412 completed batches, and `core-acceptance-90538` added 24. The final hour audit verifies empty processing/delivery queues and no failed work for that run. Prior runs such as the capacity replay and local API smoke were not recreated. Old operator acknowledgements/audit history were not recovered; incidents above were recomputed from recordings. No permanent collector service is installed. Authorized one-hour trial `178150` has completed successfully and released both GPUs; no jobs remained for this account at the final checkpoint.

Latest validation: **211 tests passed** against disposable PostgreSQL, including raw retirement before a lost server reply, restart-safe cleanup, source identity continuity, quota/free-space failure, byte-exact bounded logs, signals and node-child failure propagation. Ruff/formatting, shell syntax and diff whitespace checks passed. The collector checkpoint passed 155 native tests with 55 PostgreSQL tests skipped. The latest PostgreSQL suite passes all 211, including the real-model recorded-episode proof and duplicate retry checks. Real Mac subprocess tests exercise the rolling poller and bounded child logs. API/worker/console remain running; the new collector code is checksum-verified in a separate private HPC deployment. The console image was rebuilt for the alert feature; API/worker behavior and schema did not change. Alert changes pass TypeScript, Prettier, production build and all 21 browser cases against the production container, including future-clock, stale-state and chronological delivery cases. Real recorded data was reviewed on desktop/phone with no JavaScript errors or horizontal overflow. Native notification delivery is mocked in automated browser tests; actual macOS delivery requires user opt-in. These checks do not establish multi-day stability, scale or independent alert accuracy.

Private evidence: `secrets/hpc-recovery/2026-11-30/` contains old capture recovery, fresh job `177516` raw results/closed journals with SHA-256 inventory, and `lens-restored.dump` (PostgreSQL custom-format archive, readable table-of-contents verified). No isolated restore drill or off-machine backup has been performed. Deployment manifest and smoke log are under `spool/hpc-deployments/`; restored replay state is under `spool/restored-hpc/` and `spool/restored-label2/`. These ignored artifacts and credentials do not travel with Git. Historical Label 2 CSVs and model fixtures remain tracked; image contexts exclude raw/private artifacts.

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

### Current Mac and SJSU connection

Local Compose project `lens-local-ingestion` runs PostgreSQL, API, inference worker, incident worker and console. Python 3.11.18 is installed in the locked `.venv`. API and console listen only on loopback at the URLs above; no public ingress is running. Source-read permissions in API/worker images now support non-root runtime even when checkout files were mode 0600; secret permissions remain private.

SJSU access currently uses a private UTM Ubuntu VM with OpenConnect 9.21 and Student-SSO (`sjsu-student-okta`), allowing the host's existing VPN to remain active. Resume using private `secrets/sjsu-vpn/README.md` and `ssh_config`; VM image, keys, host verification and authentication are machine-local. User enters VPN/Duo/SSH credentials directly. Do not put passwords or auth cookies in chat or logs. SSH uses the verified university host through the VM; active SQLite belongs on approved local disk, never NFS.

The private delivery route is a reverse SSH forward from HPC `127.0.0.1:18000` to Mac `127.0.0.1:8000`. Re-establish it after reconnect as documented in [the HPC runbook](hpc-demo.md); it is session-dependent, not a permanent endpoint. Both the Mac backend and SSH/VPN must remain available for delivery. Dedicated reader/local publisher/HPC publisher token files are under ignored `secrets/`. A fresh private source deployment and successful short job validated this route; do not assume other old deployment directories use current code.

### Managed recording deployment and completed validation

The managed-recording source package is isolated from older deployments. Private
artifacts and SHA-256 source manifest are under `spool/hpc-segment-trial/`.
The smoke deployment ends `_20261201_409e062`; the hour-long deployment ends
`_20261201_trial`. Both use the existing scoped publisher credential and private
reverse SSH route. `LENS_DEMO_SECONDS=3600 bash scripts/start_hpc_demo.sh` selects
the one-hour target with a 61-minute allocation ceiling. Old uploaded source
roots remain unchanged. Read [the recording/run procedure](hpc-demo.md#managed-raw-recordings-and-child-logs)
before using the destructive-to-managed-segments opt-in mode. Never point cleanup
at historical experiment directories or place active SQLite on NFS.

Trial `178150` completed on g2/g4 (Slurm COMPLETED/0:0, elapsed 3,601 seconds).
Its finite launcher/gateway and local watcher finished. The private delivery-route
interruption lasted two minutes, with 83 pending batches observed before full
recovery; the Mac API remained running. This is an endpoint-unreachable drill,
not a database outage. The final automated audit is
`spool/hpc-segment-trial/audit-178150/report.json` (`passed: true`). It verifies
14,396 raw-to-journal/API samples and 77,220 steps, contiguous sequences, all
2,412 batches processed, no failed/pending batches or dropped records, zero
remaining managed raw files and intact closed SQLite state. Sampled raw storage
peaked at 552,445 bytes; this is a checkpoint maximum, not continuous peak tracing.

Each source has sample sequences 0–7,197; each rank has steps 1–38,610. Polling
mean was about 0.50015s and P95 0.5001s; observed maxima were 0.918s/0.844s.
Poller CPU totals were 67.8s/70.4s over the hour (~1.9–2.0% of one core), with
reported max RSS 21,620 KiB each. These include `/usr/bin/time` child CPU
accounting; aggregate simultaneous child RSS and causal training slowdown were
not measured. The private post-run `lens-after-run.dump` archive is readable;
no isolated restore or off-host backup drill has been done.

Authentication, forwarding, tmux and audit scripts are runtime state outside Git.
Read the private connection runbook to reconnect; no public ingress was enabled.
The completed smoke audit is
`audit-178148/report.json` (`passed: true`), with 279 contiguous samples/node and
870 contiguous steps/rank. Both smoke pollers peaked at 21,620 KiB RSS and used
3.07–3.24 CPU seconds over roughly 140 seconds (~2–2.3% of one core). These are
resource-use observations, not a causal training-overhead comparison. Its
`lens-after-run.dump` archive table of contents passed; no restore/off-host drill
was performed. Standalone CLI rejection of managed inputs was added locally
after trial upload; that guard does not affect its rolling-gateway code path.
Source manifests pin each actual uploaded version; do not overwrite the active
deployment while testing.

### Observed scheduling feasibility (December 1)

Slurm `--test-only` accepted one-P100 requests at the configured ceilings:
`gpuqs` 2 days + 1 hour, `gpuqm` 7 days + 1 hour, `gpuql` 14 days + 1 hour.
No long job was submitted. GPU partition QoS limits this user to two nodes;
QoS preemption/requeue is configured. A finite allocation can keep the collector
running independently of its submitting terminal, as job `178147` verified;
it is not an uninterrupted or permanent monitoring service. Cron exists and
`crond` is active on the login host; this user had no entries, none were added,
and site policy on recurring/persistent monitoring has not been established.
See [scheduling evidence and limits](hpc-demo.md#longer-allocations-and-cron-feasibility).

Private evidence for job `178147` is under `spool/hpc-lifetime-experiment/`,
including submission script, non-submitting validation output, running/final
scheduler checks, gateway log, raw/state archive and API reconciliation. This
fresh run is newer than the November 30 database backup. The backend/console
were reachable; VPN and HPC SSH were reauthenticated by the user. No cron,
permanent service or long GPU reservation is left running.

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

1. **Core monitoring loop:** functionally implemented and verified locally: collection, actual model labels, UI and selected-run in-app/browser alerts. The final hour-run audit passed. The user enables browser/macOS notification permission; independently qualify healthy/pause/contention runs and trigger-to-alert latency before claiming production alert accuracy. Keep unavailable evidence explicit; never force labels to satisfy a demo. Additional hosting, scale and playback controls follow core acceptance.
2. **Qualify long-running collection:** one-hour/256 MiB outbound retention and managed raw/log bounds are implemented; the new short distributed smoke test passed. One-hour trial `178150` and its final automated audit passed, including the two-minute private delivery-route outage and complete queue recovery with no drops. Paired training-overhead controls, preemption/restart qualification, multi-day stability and site-approved execution/storage remain pending. A disconnected gateway can hit the raw 16-segment cap after about 16 minutes; completed-run directories still accumulate. Local loss counters exist; dedicated server-side loss reporting remains pending. Archival CLIs keep their prior behavior.
3. **Authorized coverage:** collect from every GPU in the authorized allocation, test overhead, restarts and multi-source fairness. Current demos allocate two nodes; always-on all-cluster coverage requires administrator/site-supported deployment. No SSH access grants permission to collect arbitrary other jobs. Multi-GPU model input mapping needs qualification before serving.
4. **Model qualification:** independently evaluate causal features, completed-step adaptation, health/pause/contention discrimination and alert metrics on held-out runs; quantify collection/recording overhead. Preserve existing compatibility fixtures and version artifacts/policies explicitly.
5. **Release and scale:** retention/rollups, storage growth/partitioning, load testing, backup/restore, CI/release gates, authentication for public UI, then approved AWS deployment. Introduce a broker/managed services only when justified by measured load and budget. Server-delivered notification channels, individual user identity, incident retention/archiving and operational alert SLOs need separate implementation and validation. Remediation remains deferred.

6. **Controlled recorded demo (later):** Start/Pause/Resume/Stop/Reset, unique replay runs, explicit Demo labeling, original-time playback and healthy-history priming. It must use the actual ingestion/model/incident path and remain isolated from live notification routes.

User choices: containerize application workflows when practical; use industry practices; prioritize clear, useful investigation UX; PostgreSQL/local Compose now, AWS free-tier-oriented later with demo upgrades possible. The initial Streamlit preference was superseded by approval to improve the product UI; React is now the primary investigation console, Streamlit remains supported.

## Working agreement and continuation prompt

Every feature must update this document's current state, checks, limitations and next steps before completion. Keep detailed procedures in linked runbooks. Never commit without explicit approval for the reviewed scope; messages must describe concrete changes. No co-author, AI attribution or generated-by trailers. Split work into reviewable commits. Do not push, merge, publish or amend without authorization. Preserve unrelated `tmp/` user materials and existing private state.

Suggested continuation instruction:

> Read AGENTS.md and docs/project-info.md, inspect git status and recent commits, then implement the first unfinished item in Required next work. Preserve local state, distinguish historical detections from current alerts, update the handoff after the feature, run appropriate checks and leave changes uncommitted until I explicitly approve committing them.

## Feature history and references

- December 1: prioritized the core data → model → labels → UI → user-alert loop. Added independent selected-run alert banners and opt-in browser notifications with replay/freshness/duplicate safeguards; the new integration proof uses actual recorded measurements and saved-model outputs through recovered incident/API state. The selected-run feature is verified by 211 PostgreSQL tests and 21 production-container browser tests, plus the actual backend/UI acceptance run and the completed one-hour HPC audit. Browser OS delivery remains a user permission check.
- December 1: added managed raw segments, durable cursor-based retirement, free-space/quota failure handling, bounded signal-aware child logs and configurable finite demo duration. Short job `178148` delivered 558 samples/1,740 steps; final full suite 210 passed. One-hour job `178150` passed final outage/retention qualification: 14,396 samples/77,220 steps, zero loss, completed/released allocation, automatic reconciliation and private backup passed. Committed in `d817f8f`; the independent container runtime permission fix is `e4ada2b`. Both signatures were verified; neither commit was pushed.
- December 1: checked account/partition/cron feasibility; validated long GPU time requests without submission and completed collector-only job `178147` (150 measurements/16 batches). Saved raw/state/API reconciliation; documented finite job limits, preemption and unresolved site policy. No production code changed or broad test suite repeated.
- November 30: completed-step collection/storage/publishing and per-rank console evidence; last earlier checkpoint `a2d76ac`.
- November 30: saved-model verification, leased PostgreSQL inference worker and versioned predictions/read API in `d9231a9`; classification console panel in `4936f30`.
- November 30: bounded source health timelines, sustained detection/recovery evidence, aligned chart bands and node/time drill-down in `5649b73`; 164 Python/12 browser tests passing.
- November 30: durable incident lifecycle, ordered audit events, five/ten-minute model context, operator acknowledgement and incident console; 170 Python/14 browser tests passing. Committed in `fb78523` (backend) and `79604c7` (console).
- November 30: restored Mac backend and historical captures; implemented one-hour/256 MiB live outbound retention, crash-safe cleanup and allocation-lifetime collector mode. Private VM/VPN + SSH delivery validated by completed job `177516` (559 samples/1,226 steps); 194 PostgreSQL-suite tests passed. Outbound storage/lifetime work is committed in `d817f8f`, along with the later managed-recording follow-up. Administrator-supported always-on coverage remains pending.
- November 30: portable project handoff and repository instruction to update it after each feature. This documentation commit follows the three implementation commits above; all are local until separately pushed or transferred.

Detailed sources: [implementation plan](implementation-plan.md), [backlog](implementation-backlog.md), [product direction and Aria research](product-direction.md), [development](development.md), [ingestion and worker](ingestion.md), [contracts](contracts.md), [React console](console.md), [Streamlit and migrations](monitoring.md), [HPC demo](hpc-demo.md), [model documentation](../model/README.md). Earlier checkpoint paragraphs in detailed runbooks are history; the current summary here and current code determine present status.
