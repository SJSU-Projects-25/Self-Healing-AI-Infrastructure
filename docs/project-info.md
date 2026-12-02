# Project information and handoff

Last updated: **December 1, 2026**, America/Los_Angeles. Branch at this checkpoint: `feat/hpc-demo-delivery`. This is the current handoff for continuing on another machine or with another assistant. Read it first, then inspect `git status` and recent commits: running services and local data may have changed since this checkpoint.

## Purpose and current result

Self-Healing AI Infrastructure (LENS) is the SJSU CMPE 295 project for diagnosing distributed GPU training problems using GPU, InfiniBand and training-step telemetry. Prioritize cluster operators/platform engineers and developers investigating slow jobs. The intended minimum is lightweight collection across authorized nodes, five-second HTTPS batches, bounded outage storage, server-side saved-model processing, real-time investigation and confirmed alerts. Automatic remediation follows monitoring and alerting.

**Working today:** workload-lifetime Slurm collection → node-local live delivery with bounded outage storage → authenticated FastAPI/PostgreSQL → saved-model predictions → persisted incidents → a default live cluster workspace with automatic refresh, aligned GPU/memory/InfiniBand/completed-step graphs, a secondary All nodes view for Slurm inventory/queue reports alongside the primary live GPU/model view, in-app alerts and opt-in browser notifications across observed live jobs. Saved captures remain available for investigation. Optional TLS SMTP delivery is implemented but disabled pending private sender credentials. Schema 0007 adds ordinary 24-hour raw retention, five-minute history and indefinite Label 2/incident evidence with adjacent run-wide context; schema 0008 adds separate five-minute scheduler summaries and latest node reports. Schema 0009 adds durable email delivery receipts. See [live workspace and retention](live-workspace.md). This is a private experimental deployment on shared authorized allocations, with all scheduler-visible nodes now shown, while detailed GPU/IB measurements remain allocation-scoped. The login-side feed is not a privileged node service or an uptime guarantee. Destructive model-driven remediation remains disabled.

For the goal and behavior without implementation jargon, start with
[LENS in plain language](project-explained.md). The current scope is monitoring
**while an authorized GPU training job runs**, not a permanent GPU reservation.
The model recognizes communication patterns; arbitrary job-dependency/CPU failure
diagnosis and automatic repair are not implemented.

## Core delivery acceptance

Priority confirmed by Ashish on December 1: **get measurements → feed the saved
model → persist predictions/labels → display them → alert the user**. This local
experimental slice is functionally implemented. Deployment scale and extra demo
controls do not replace acceptance of this loop.

| Core delivery | Current result and evidence |
| --- | --- |
| Get data | Workload-lifetime `scripts/start_monitoring.sh -- command ...` starts/stops collection with a supplied training workload. A finite real two-node network-contention demo exercises live GPU/IB/completed-step uploads. The latest run and verification are recorded below. The new launcher reads/publishes on each allocated node; shared storage holds closed recovery archives rather than live inputs. The independent scheduler feed remains separate from GPU/model measurements. |
| Feed the model | Authenticated ingestion queues work in PostgreSQL; the saved-model worker processes it outside requests with retry/fencing and versioned provenance. |
| Predict and label | Eligible observations receive the actual model's healthy/pause/contention label and scores; missing inputs retain warming-up/unavailable status. Recorded API evidence has 826 healthy and 480 contention outputs. The integration proof and actual backend acceptance run `core-acceptance-90538` consume recorded measurements and obtain 47 contention/133 healthy/60 warmup outputs plus one recovered incident, without overriding predictions. |
| Show in the UI | Default live workspace automatically refreshes across observed live jobs; coverage, metrics, aligned graphs, versioned model timeline and retained history are visible without selecting a capture. Source health tracks, per-observation classifications/scores, job/node/time filters and durable incident/evidence history are served by the React console. |
| Alert users | `RunAlerts` independently polls all observed live jobs from the default workspace (or the selected run in investigation), displays confirmed/recovered/unknown evidence, and supports explicit opt-in native browser notifications for fresh confirmation/recovery transitions. Replay, old/future evidence, duplicate polls and initial page-load incidents do not send browser alerts. |

Default workspace alerts cover **all observed live jobs while its tab is open**, independently of chart filters; investigation alerts cover its selected run. User choice is in-app banner plus browser notifications. Native OS delivery requires browser/macOS permission and remains best-effort. Optional SMTP email is now implemented separately, disabled until sender credentials are supplied; the requested recipient is saved privately. Closed-tab push, webhooks, user routing and production alert accuracy/SLO qualification remain outside this version. Reader credentials remain server-side and loopback-only. See [workspace usage and limits](live-workspace.md).

## Architecture and component map

```text
Allocated Slurm nodes
  src/telemetry_poller.py -> CSV GPU/IB measurements (optional bounded segments)
  src/ddp_workload.py + src/training_progress.py -> opt-in completed-step JSONL (optional bounded segments)
       | node-local recordings and journals (new workload launcher)
Per-node gateway: scripts/run_demo_gateway.py + lens/node_monitor.py
  lens/collection.py + lens/progress_collection.py + lens/spool.py
       -> five-second JSON + SQLite journals, bounded live outbound retention
  lens/publisher.py -> HTTPS, validated durable receipts + SQLite acknowledgements
       | per-node loopback SSH forward through the login host
       | existing private reverse SSH forward to the Mac API
Login coordinator: lens/node_drain.py -> closed archives/recovery -> terminal outcome
FastAPI: lens/api/ -> atomic raw batches and indexed telemetry/progress in PostgreSQL
       | durable batch inbox with fenced, run-scoped leases
Worker: lens/worker.py + lens/storage/worker.py + lens/inference.py
       -> verified model, bounded temporal context, persisted prediction/eligibility records
Incident worker: lens/incident_worker.py + lens/storage/incidents.py
       -> cursor-checkpointed incidents, ordered events, saved 5/10-minute context
       | reader-scoped API
Next.js/React: console/ -> telemetry, completed-step charts, ML classifications, health/detections
       -> default live workspace, scoped history, all-live-job in-app/browser alerts
Retention worker -> five-minute summaries, protected critical context, durable duplicate receipts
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

PostgreSQL currently acts as both storage and the durable work queue. No Kafka, Redis, SQS, Cassandra or DynamoDB dependency is required. This isolates model computation from HTTP requests, but all incoming data still writes to PostgreSQL. Ordinary retention and five-minute rollups are implemented; partitioning, overload measurement and a separate broker remain future scaling decisions. AWS has not been deployed; use a small/free-tier-oriented footprint when deployment is approved.

## Implemented features and boundaries

1. Locked Python development environment, versioned contracts, legacy conversion and model regression fixtures.
2. Atomic authenticated ingestion, semantic deduplication/conflict rejection, explicit migrations and scoped bounded reads. Separate hashed publisher/reader credentials; reader secrets remain server-side.
3. Finite two-node HPC demo, private SSH forwarding or HTTPS delivery, durable CSV cursors/outboxes and publisher acknowledgements. SQLite uses compute-node local disk during live collection and login-node local disk for archive recovery, never active NFS state.
4. GPU identity/model/capacity via telemetry-v2. Historical missing identity/capacity remains unknown; utilization is kernel activity, not useful compute efficiency or MFU.
5. Distinct completed DDP steps with training-session/rank identities, explicit GPU completion timing, warmup exclusion and clock-discontinuity quality flags. Legacy running averages are not presented as causal instantaneous steps.
6. Durable asynchronous inference: one leased batch/run at a time, parallel work across runs, fenced completion, bounded retries and idempotent predictions. Schema upgrade/downgrade/rebuild and restart behavior have integration coverage.
7. React classification panel: whole-window class/eligibility counts, newest 20 outputs, model scores/version, queue state and measurement/processing timestamps. Explicit refresh and node/time filters apply.
8. Model health tracks, detection summary, exact observed abnormal periods shaded on GPU/network/completed-step charts, source/time drill-down and recovery evidence. Historical data is labeled recorded; missing data is never healthy.
9. Persistent incident worker with stable IDs, atomic checkpoints/state/events, suspected → confirmed → recovered lifecycle, stale/dismissed evidence, saved 5/10-minute model context and an in-app incident inbox. Acknowledgement requires a separate operator credential, records review without resolving health, and is idempotent. This is experimental local functionality; no server-delivered notifications or remediation.

10. Opt-in live rolling spool: one-hour measurement/enqueue age limit and 256 MiB combined retained SQLite/payload budget; prompt acknowledged cleanup, oldest-first eviction, persistent loss counters and crash-safe retirement. Standalone archival/replay commands preserve their inputs. Poller zero-duration mode follows workload lifetime with signal/exit cleanup; gateway zero-deadline mode requires explicit rolling state. Raw archives/logs are outside the outbound bound and have a separate managed policy below. See [allocation lifetime and retention](hpc-demo.md).

11. Opt-in managed raw recording: 4 MiB/60-second numbered segments, at most 16 per stream, 64 MiB filesystem reserve checks, synced seals and cursor-based raw retirement. Session/sample sequence remains stable across CSV segments; step identities are unchanged. Raw quota or logging failure stops the owned workload rather than silently delete unread recordings. Poller/training/gateway child logs retain three 1 MiB files each with signal forwarding and preserved failure codes. Fresh demo submissions enable managed mode; standalone writers remain archival by default. Completed run directories and historical research archives are excluded. No server schema, model or wire-contract version changed.

12. Proactive alerts (now also all-live-job workspace scope): independent two-second server-time polling of durable incidents, a top-level banner unaffected by chart filters, and user-triggered browser permission. Initial load is a baseline, phase identities suppress duplicate polls/reloads, and replay/old/future transitions are withheld. Stale/error/incomplete states remain explicit. That browser-alert slice introduced no schema, model or backend contract version. Browser preferences and the bounded last 200 phase keys are local to the browser, not a server delivery guarantee.

13. Live cluster workspace and retention: `/cluster` and bounded `/cluster/history` plus per-run `/history` merge raw and rollup statistics without double counting protected detail. Ordinary raw retires only after measurement/receipt age >24 hours and inference/incident safety checks; Label 2 or incident windows and adjacent five-minute context across all nodes in that run stay detailed indefinitely. Batch hash/identity receipts survive envelope compaction; new late data behind the watermark/context is rejected and requires a new replay run. Transactional bucket progress and conservative downgrade guards have PostgreSQL tests. Summary/critical growth remains unbounded; backups and storage monitoring still matter.

14. Workload-lifetime launcher: `start_monitoring.sh` accepts a command as argv, starts one-P100-per-node collection and a detached per-job gateway, cleans children on workload exit, drains sources and authenticates a terminal outcome. `stopped`/`failed` is explicit, while silence is stale/unknown. One-hour post-allocation drain retries remain bounded; state is retained on failure. The synthetic bundled workload can use exported master/progress settings. No cron or permanent service is installed.

15. Controlled live communication demo: `src/communication_demo.py` trains a finite small distributed linear model, runs a 90-second rate-limited RDMA competitor between its two allocated nodes, then continues through recovery. No model output/threshold is overridden. Dedicated bootstrap/competitor ports, node-list checks, duration/rate limits and signal cleanup constrain the experiment. See [operation and evidence](contention-demo.md).

16. Optional email worker: schema 0009 and `lens/email_alerts.py` provide verified TLS SMTP, per-event/recipient receipts, bounded retries and live/freshness/cluster isolation. It sends initial confirmation and recovery, suppressing stale-resume re-confirmations and replay. SMTP/commit ambiguity can duplicate delivery; messages older than the enqueue/retry bounds are skipped/expired. The default stack never starts it; credentials and inbox delivery remain unverified. See [email setup](email-alerts.md).

17. Node-local live transport: the workload launcher starts one private local recording/gateway pair per allocated node and prints a dashboard URL/run ID. Compute-node SSH forwards reach the existing login-side API tunnel without opening a public listener. Global rank placement is preserved; node gateways do not finalize the run independently. Closed token-free archives retain cursor/outbox identities for bounded automatic login-side recovery, then a single coordinator finalizes after every stream drains. The launcher disables automatic Slurm requeue; forced-kill/reboot and multi-GPU recovery remain unqualified. See [one command and recovery](node-streaming.md).

18. Latency and lifecycle follow-up: live inference uses a one-second arrival-ordering wait while retaining bounded missing-step deferral. Browser alerts poll every two seconds independently of metric/chart refresh. Both suspected and confirmed incidents wait for actual processing silence before wall-clock expiry; measurement age and genuine missing inputs remain explicit. Confirmation/recovery evidence thresholds, saved-model scores and serving artifacts are unchanged.

### Model and detection semantics

- Database head: **`0009_email_delivery`**. The additive email migration creates event/recipient attempt receipts; its downgrade removes those receipts without deleting incident evidence. The additive scheduler migration does not requeue GPU/model work; downgrading 0008 removes scheduler summaries and reports. Downgrade after compaction requires restoring a pre-retention backup. Apply migrations explicitly; API startup does not create/upgrade schema.
- Active model: **`health-rf-eb9d4be-4e9f5ca0`**, from upstream retrained revision `eb9d4be`; 53 features, healthy / allreduce_pause / ib_contention classes.
- Active feature policy: `legacy-health-v1-contiguous-v1`; experimental stage. `model/serving-manifest.json` pins hashes, feature order, runtime and AllReduce threshold **0.39840732939756723**. Original `model/baseline-manifest.json` is retained unchanged as historical evidence. The active integrity test checks the serving manifest; old documentation test failures refer to earlier checkpoints.
- Runtime: Python 3.11, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.7.2, joblib 1.5.2; `uv.lock` pins dependencies.
- Inference requires valid critical inputs and **30 seconds of contiguous history**, maximum 1.5s gaps and bounded context (5,000 rows). Missing inputs produce warming-up/unavailable/unsupported status, not imputed health. Late data behind a checkpoint is marked for historical recomputation.
- Live completed steps join backward only with unambiguous single-GPU/single-declared-rank placement and freshness ≤1.5s. Multi-GPU-per-node model serving is unsupported. Legacy replay step proxies are explicitly marked. These adapters have compatibility tests, not independent production alert validation.
- Health API policy **`sustained-v1`**: ≥5s and ≥3 consecutive same-state abnormal observations within one source/collector session. Gaps >1.5s, unknown outputs, duplicate times, state changes and session changes break continuity. Recovery requires the immediately following contiguous healthy segment to last ≥5s. Terminal recent live evidence becomes “Recovery not observed” after ten seconds without new evidence.
- Detections are **read-time projections of the selected window**, not durable incidents. Narrowing a window can shorten/remove one. At most 2,000 source/time cells, up to 120 cells/source, and the latest 100 detections are returned with total/truncation metadata. Mixed cells prioritize abnormal presence and expose counts; color does not establish continuous duration. Chart bands show those returned sustained detections across selected sources.
- Incident policy **`incident-v1`** independently persists source lifecycle across chart windows. Suspicions confirm after ≥5s/≥3 contiguous abnormal outputs; recovery confirms after ≥5s healthy. Short healthy interruptions remain one confirmed incident. Gaps/unknowns/session changes cannot recover it. Ten seconds without freshly processed source evidence marks confirmed evidence stale (measurement age remains separate); delayed measurement-contiguous evidence can recover it. Late inputs do not rewrite history. Cursor, state and audit changes commit together in 500-output chunks; a restarted worker resumes from its checkpoint. Unresolved incidents remain visible beyond the selected window; recovered/dismissed ones follow it. Acknowledgement is independent, scoped, operator-only and audited.
- Five/ten-minute context contains past model output counts, withholding statuses and observed span at confirmation/recovery, constrained to source/session/model and a prediction snapshot. It is not a full independent causal baseline or measured job impact; short recordings are explicitly partial.
- Probabilities are model scores, not calibrated reliability. Email is implemented but disabled pending SMTP credentials; destructive automatic actions remain disabled. Model input compatibility and a convincing recording do not establish alert accuracy or training root cause.

## Verified data and latest checks

Current node-local acceptance (December 1): **`gpu-job-178311` on g2/g4 passed the one-command training → live measurements → actual saved-model contention → confirmation → recovery sequence**. Slurm completed 0:0 in 4:38 and released both GPUs. Both source streams drained with zero losses; API state is `stopped`, with **1,104 measurements, 25,818 completed steps and 438 completed batches**, zero queued/failed processing and unique stored prediction IDs matching every sample. The model produced 603 healthy/361 contention outputs, 120 warmup and 20 unavailable records. The browser handler received exactly two confirmation and two recovery alerts, without JavaScript errors.

The faster queue/polling build observed initial confirmation at **13.7s** and recovery at **14.4s** after the planned phase boundaries. Rendered-source timestamp freshness P95 was **7.3s**; one observed timestamp-age outlier reached **15.7s** (second-rounded conservatively). Receipt P95 was about 8.1s for measurements/7.3s for steps, with tails around 19s. These are an observed post-warmup P95 freshness/initial-alert acceptance result, not an every-sample/render SLA or independent alert accuracy qualification. A brief actual evidence-silence interval produced one stale/resume pair per source; IDs survived and notification deduplication held. Healthy-flow repeated stale/confirmed oscillation was removed rather than suppressing genuine silence.

Earlier node-local episodes are preserved: `178302` delivered 1,102 samples/25,826 steps with ~6.7s rendered P95, 18.9s confirmation and 21.0s recovery, exposing the remaining measurement-age lifecycle noise. `178308` delivered 1,122 samples/25,478 steps with two recovered incidents and exactly six lifecycle transitions after that fix, but confirmation at 20.8s narrowly missed the proposed 20s goal. Reducing the initial queue wait from three to one second and alert polling from five to two seconds led to the latest result above. No model threshold, observed value or predicted label was overridden.

Current checks: **265 Python/PostgreSQL tests and all 30 production-console browser tests pass**, including faster settled-work eligibility, bounded late-step handling, preserved chart mounting, a sub-five-second alert-poll regression, node delivery retry, global rank placement, archive bounds/traversal rejection, cursor relocation, original batch IDs and idempotent recovery. TypeScript, Prettier, Ruff/formatting, shell syntax, production builds and whitespace checks pass. Real CPU-only compute probes verified the private SSH/API route and XFS-backed local `/tmp` on both g2/g4; live episodes verified both allocated publishers. The endpoint-outage/recovery paths have native/disposable tests, not a forced whole-cluster outage or node-kill drill. Native OS/email delivery, forced allocation loss and causal training-overhead controls remain unverified.

Private evidence is `spool/node-stream-demo/<job>/` (reports, complete prediction pages, node archives, per-stage timings, images and notification-handler records), with connection/source metadata in `secrets/node_stream_demo.json`. Collector hashes and deployed image IDs distinguish the tested versions. The latest node/incident/worker/console versions are deployed privately; schema remains **0009**, serving model and wire contracts unchanged. This follow-up is committed locally in the signed series below; nothing was pushed. See [one-command use and recovery](node-streaming.md). No GPU allocation remains running after these tests.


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

The backend was recreated on this Mac using new private credentials, not restored from the old full database. The earlier December 1 checkpoint had **232 completed batches**, with zero pending/processing/failed. Managed-recording smoke job `178148` added 67 delivered batches; hour-long trial `178150` added 2,412 completed batches, and `core-acceptance-90538` added 24. The final hour audit verifies empty processing/delivery queues and no failed work for that run. Prior runs such as the capacity replay and local API smoke were not recreated. Old operator acknowledgements/audit history were not recovered; incidents above were recomputed from recordings. No permanent collector service is installed. Prior one-hour trial `178150` completed and released both GPUs. Workload-lifetime validation `gpu-job-178202` completed on g2/g4 and its terminal drain is now reconciled. Recovery run `gpu-job-178232` was intentionally cancelled to release resources for the finite contention experiments (5,466 samples/29,668 steps); its API terminal state is `failed`, reflecting cancellation rather than a natural workload finish. The scheduler collector continues independently of GPU allocations.

Previous alert checkpoint: **211 tests passed** against disposable PostgreSQL, including raw retirement before a lost server reply, restart-safe cleanup, source identity continuity, quota/free-space failure, byte-exact bounded logs, signals and node-child failure propagation. Ruff/formatting, shell syntax and diff whitespace checks passed. The collector checkpoint passed 155 native tests with 55 PostgreSQL tests skipped. The latest PostgreSQL suite passes all 211, including the real-model recorded-episode proof and duplicate retry checks. Real Mac subprocess tests exercise the rolling poller and bounded child logs. API/worker/console remain running; the new collector code is checksum-verified in a separate private HPC deployment. The console image was rebuilt for the alert feature; API/worker behavior and schema did not change. Alert changes pass TypeScript, Prettier, production build and all 21 browser cases against the production container, including future-clock, stale-state and chronological delivery cases. Real recorded data was reviewed on desktop/phone with no JavaScript errors or horizontal overflow. Native notification delivery is mocked in automated browser tests; actual macOS delivery requires user opt-in. These checks do not establish multi-day stability, scale or independent alert accuracy.

Private evidence: `secrets/hpc-recovery/2026-11-30/` contains old capture recovery, fresh job `177516` raw results/closed journals with SHA-256 inventory, and `lens-restored.dump` (PostgreSQL custom-format archive, readable table-of-contents verified). No isolated restore drill or off-machine backup has been performed. Deployment manifest and smoke log are under `spool/hpc-deployments/`; restored replay state is under `spool/restored-hpc/` and `spool/restored-label2/`. These ignored artifacts and credentials do not travel with Git. Historical Label 2 CSVs and model fixtures remain tracked; image contexts exclude raw/private artifacts.

Current scheduler validation: **236 Python/PostgreSQL tests passed**, including explicit stale-feed retention. The full prior suite remains included. **30 browser tests passed against the deployed production console**, including all 27 earlier cases, all-node filter/alias/model-coverage and stale-report cases, and the primary GPU/ML versus secondary scheduler navigation regression. The default page does not fetch/render scheduler inventory; switching views preserves GPU dashboard panels and the model alert monitor. Real desktop/phone checks verified the primary view, secondary 70-node view, return navigation, zero JavaScript errors and no horizontal overflow. Backend/collector tests were not rerun for this final UI-only change; their 236-test result is the preceding scheduler checkpoint. TypeScript, Prettier, Ruff/formatting, shell syntax, migration/model parity and production image builds pass. The real production dashboard showed 70 nodes, 45 GPU nodes/57 configured GPUs, allocations, queue counts and zero JavaScript errors/phone overflow. Screenshots are saved privately. Scheduler transport receipt mismatch/auth-redaction and outbox age/byte-bound/restart checks pass. Native OS notification delivery and full backup restore were not retested.

The ordinary-account scheduler collector is deployed separately on the login host and polls `scontrol --json show nodes` plus a bounded queue summary every 60 seconds. It reserves no GPU and keeps collecting after Slurm job completion. A deliberately unavailable local delivery port produced one durable pending snapshot; restarting against the correct endpoint drained it to zero with zero drops. The latest API report was fresh. Source contract `scheduler-v1`, POST/GET `/api/v1/scheduler` and the read-only console allowlist are separate from GPU/model ingestion. Current node reports are retained per five-minute bucket alongside count/sum/min/max summary counters; retries and superseded older reports do not inflate means. Summaries have no automatic expiry. There is no per-poll raw scheduler archive or new scheduler-driven incident/notification policy.

Private scheduler deployment metadata is in `secrets/scheduler_feed.json`, token in `secrets/scheduler_publisher_token`; never print it. Local-disk SQLite keeps up to one hour and 8 MiB pending payloads, records evictions, vacuums acknowledged data, and is protected by an exclusive state lock. Bounded logs support restart. A stale/missing feed does not erase inventory or imply current node/model health. Boot times/reasons and reported CPU/free-memory fields are scheduler metadata; exact per-node measurement age is unknown. An explicit `hpc.coe` alias suffix joins this SJSU inventory to known collector hostnames; duplicate aliases are rejected. Other users' direct GPU/IB/step metrics remain unavailable/unverified.


Previous shared-file live-demo acceptance (December 1): **run `gpu-job-178252` on g2/g4 verified healthy → actual Label 2 → two confirmed incidents → healthy → recovery of those same two incidents**. The real production dashboard displayed both confirmations; its headless notification recorder observed exactly two confirmation and two recovery notifications with no JavaScript errors. First confirmation-handler delivery was about 18.4 seconds after the planned contention phase began; recovery-handler delivery was about 21.3 seconds after the planned recovery phase began (RDMA connection/margin overhead makes these phase-relative times, not exact packet-injection latency). No predictions, measurements or thresholds were overridden. The workload completed naturally (Slurm COMPLETED/0:0), released both GPUs and finalized as API `stopped`: **1,102 samples, 25,678 completed steps, 361 completed batches**, zero failed/pending processing or outbound losses. The saved model produced **599 healthy and 363 contention outputs**, with 120 warmup and 20 unavailable observations. Two incidents recovered; three shorter suspicions were dismissed. All 1,102 prediction identities and both original recovered IDs were reconciled with the gateway's closed totals; outbound state is 128 KiB. `spool/contention-demo/178252/report.json` has `passed: true`; private logs, closed journals, phase markers, all predictions and browser evidence are alongside it. `secrets/contention_demo.json` records the deployment/hash/image/state paths. No GPU allocation remains running after this demo; new live data requires another monitored training job. `178237` failed early because the RDMA port collided with training bootstrap; the dedicated port range and regression now prevent that. Run `178238` completed with 1,106 samples/25,788 steps, zero drops/pending delivery and API `stopped`: 253 healthy and 177 contention predictions, 63 warmup, 613 unavailable. It confirmed one incident and the real dashboard notification handler observed confirmation about 15 seconds after the planned contention phase began, but missing inputs prevented reliable recovery. No actual SMTP/macOS delivery was claimed.

That test exposed shared-filesystem write visibility delays (step delivery maximum 34.4 seconds) and the telemetry/progress arrival race. Managed recordings now periodically fsync once per second; inference defers missing-step live work for at most 15 seconds after batch receipt, without spending failure attempts or blocking other runs. Genuine missing values remain unavailable. The intermediate verification `178241` was cancelled when the source-buffering cause was established. Run `178242` completed on g5/g7 with 1,102 samples/25,796 steps and zero outbound drops/pending batches; classifications became much more complete, but fresh suspicions were expiring between five-second batches. The `incident-v1` implementation now allows ten seconds after fresh source predictions are processed before expiring an unconfirmed suspicion; measured-time continuity/confirmation thresholds and unknown-data safeguards remain unchanged. Confirmed stale evidence still requires actual contiguous healthy evidence for recovery. Run `178252` verifies that fix on g2/g4, without forcing labels. Initial warmup and terminal missing steps still remain unavailable. Confirmed incident status can briefly alternate stale/confirmed when processing delay crosses the ten-second measurement-age threshold; source/model freshness remains separate, the incident ID survives, and browser/email confirmation deduplication prevents repeated initial alerts. Reducing that lifecycle-status noise remains follow-up work; it did not prevent observed recovery.

Previous workload `178202` completed successfully (Slurm COMPLETED/0:0, elapsed 46:05) and released both GPUs. Its final GPU-read error emitted index -1 and blocked the fixed-source batcher. `lens/collection.py` now attributes an empty read-error observation only to a sole declared nonnegative GPU slot on the same node, preserving missing GPU values, explicit `read_error` quality and absent hardware context. Ambiguous mappings and unknown rows containing actual GPU measurements remain rejected. The saved model withholds classification for missing inputs; no hardware readings or labels are fabricated. After backing up the closed journal, the fixed gateway reconciled all **11,053 samples and 60,000 completed steps**, with zero pending outbound batches/losses and 128 KiB closed outbound state. The reader API confirms **`collection_state: stopped`**. Earlier live restart checks also recovered buffered data without drops after the bounded logger resume fix. The recovery verifies terminal delivery/finalization, not a new full raw-identity/backup-restore audit.

At the previous shared-file checkpoint, source sync and bounded waiting improved usable model coverage but did **not eliminate all shared-filesystem/processing lag**. The new launcher bypasses that shared-file path as described above. The final run still had step-delivery tail observations around 35.7 seconds (median about 5.9 seconds after initial warmup), and the measurement-age stale threshold can briefly mark a continuing incident stale between batches. This episode's 18.4/21.3-second handler delays are measurements, not a latency guarantee. These older timings remain historical evidence; current node-side delivery acceptance is recorded separately. No production latency guarantee is established.

Previous combined verification: **254 Python/PostgreSQL tests passed** against the full current source, including schema up/down/model parity, periodic source sync and sync failure, delayed-step arrival/defer/expiry/fairness, suspicion batch-boundary continuation/silence, recorded real-model proof and email freshness/retry/deduplication/stale-resume suppression. Ruff/formatting and diff whitespace checks pass; the new demo program passes compilation and explicit formatting/lint checks. The private production API/incident/model services are deployed at schema 0009; the console is unchanged. The API/incident image and remote collector hashes identify the actual versions in private metadata. The installed skill validator could not run without PyYAML; the small personal preference edit was checked by readback and unchanged frontmatter assertions. No UI source changed this turn; the 30 production browser regression cases above belong to the preceding UI checkpoint. Real current-run dashboard/notification-handler evidence is separate from OS delivery. The optional email worker is tested using substituted SMTP delivery, remains disabled, and the requested recipient lives only in ignored private configuration. Private evidence is under `spool/contention-demo/`; schema-upgrade backup inventory was checked, not restored. No model bundle, serving manifest, wire contract or destructive remediation changed.

Private state is under `spool/live-workspace/`: pre-0007 custom-format database backup, inventory/hash, deployment hashes, live reader snapshots and real screenshots. The backup inventory was checked; a full restore drill was not performed. Schema 0009 and API/model/incident/retention workers plus the production console are deployed privately. Email remains disabled. `spool/scheduler-feed/` contains the pre-0008 database backup/inventory/hash, first API response and real desktop/phone/trend screenshots; the backup inventory was checked, not restored. Collector deployment files were hash-matched against the local tree; `secrets/live_workspace.json` records connection/run/state paths without embedding credentials in documentation. The Mac backend, Docker/VPN and reverse route must remain available. The previous implementation checkpoint is committed locally in the signed series below; nothing was pushed. The newer node-local delivery, lifecycle freshness and alert-poll changes are also committed locally in the signed follow-up below. Unrelated `PROJECT_HANDOFF.md` and `tmp/` remain outside these commits. The personal explanation preference is saved in the user-level commit-review skill outside this repository and does not travel with Git.

## Start on another machine

For a sequential first-time walkthrough and repeat-run checklist, use the
[team user guide](team-user-guide.md). It covers the private laptop/HPC route,
new credentials, source deployment, real contention, browser alerts, final
delivery checks and safe cleanup. SMTP remains a separate optional setup.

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
were reachable; VPN and HPC SSH were reauthenticated by the user. No cron or permanent service was installed by that experiment. All GPU experiments are finite; check current scheduler state and `secrets/contention_demo.json` for the latest deployment rather than assuming a GPU job remains running.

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

1. **Core monitoring loop:** workload-scoped collection is the intended deployment, not 24/7 GPU reservations. Node-local delivery now replaces shared-file polling on the live path; the earlier transport bottleneck is addressed for this launcher. The fresh hardware contention/confirmation/recovery demo now passes locally: workload-lifetime collection, actual model labels, default live workspace, retained five-minute history and all-live-job in-app/browser alerts. The final hour-run audit passed. Configure and verify SMTP only when sender credentials are available; email remains intentionally disabled. The user enables browser/macOS notification permission; independently qualify healthy/pause/contention runs and trigger-to-alert latency before claiming production alert accuracy. Next qualify timing targets, overhead and alerts across more workloads and longer runs, including endpoint outages and forced allocation loss. Retain the successful finite hardware demos as acceptance evidence rather than production accuracy guarantees. Keep unavailable evidence explicit; never force labels to satisfy a demo. Additional hosting, scale and playback controls follow core acceptance.
2. **Qualify long-running collection:** one-hour/256 MiB outbound retention and managed raw/log bounds are implemented; the new short distributed smoke test passed. One-hour trial `178150` and its final automated audit passed, including the two-minute private delivery-route outage and complete queue recovery with no drops. Paired training-overhead controls, preemption/restart qualification, multi-day stability and site-approved execution/storage remain pending. A disconnected gateway can hit the raw 16-segment cap after about 16 minutes; completed-run directories still accumulate. Local loss counters exist; dedicated server-side loss reporting remains pending. Archival CLIs keep their prior behavior.
3. **Authorized coverage:** collect from every GPU in the authorized allocation, test overhead, restarts and multi-source fairness. Current workload collection allocates two nodes; the December 1 follow-up confirmed `gpuqs` QoS `gpu2nodes` caps each user at `node=2`. The user wants our own full monitoring stack with ordinary Slurm access and no administrator account. New read-only exploration confirms the controller exposes 70 nodes, including 45 GPU nodes/57 configured GPUs, with allocations, CPU load, reported free RAM, states and reasons outside our allocation. The 60-second scheduler snapshot feed and all-node UI are now implemented and deployed; next add independently defined scheduler transition alerts and richer historical per-node diagnosis; keep detailed GPU/IB/step collection and ML eligibility scoped to actual available inputs. Broader direct GPU telemetry and multi-GPU/job model mapping remain unverified. See [verified access, operation and recovery](cluster-rollout.md). No SSH access grants permission to collect arbitrary other jobs. Multi-GPU model input mapping needs qualification before serving.
4. **Model qualification:** independently evaluate causal features, completed-step adaptation, health/pause/contention discrimination and alert metrics on held-out runs; quantify collection/recording overhead. Preserve existing compatibility fixtures and version artifacts/policies explicitly.
5. **Release and scale:** retention/rollups are implemented; next measure storage growth/partitioning, load testing, backup/restore, CI/release gates, authentication for public UI, then approved AWS deployment. Introduce a broker/managed services only when justified by measured load and budget. Enable and verify the optional SMTP sender; closed-tab push/other server notification channels, individual user identity, off-host critical evidence archiving and operational alert SLOs need separate implementation and validation. Remediation remains deferred.

6. **Controlled recorded demo (later):** Start/Pause/Resume/Stop/Reset, unique replay runs, explicit Demo labeling, original-time playback and healthy-history priming. It must use the actual ingestion/model/incident path and remain isolated from live notification routes.

User choices: containerize application workflows when practical; use industry practices; prioritize clear, useful investigation UX; PostgreSQL/local Compose now, AWS free-tier-oriented later with demo upgrades possible. The initial Streamlit preference was superseded by approval to improve the product UI; React is now the primary investigation console, Streamlit remains supported.

## Local commit checkpoint

Ashish authorized committing the completed work on December 1. The focused
implementation commits are signed and their signatures were verified:

- `ce621b5`: workload-lifetime collection, authenticated finalization and protected retention.
- `864117c`: ordinary-account scheduler inventory and bounded delivery.
- `3dc8b8f`: primary live GPU/model workspace and secondary scheduler view.
- `6e4983d`: live evidence delivery, missing-step waiting and incident batch-boundary fixes.
- `539e0fe`: finite hardware training/contention/recovery demonstration.
- `73e53ea`: optional durable SMTP confirmation/recovery delivery, disabled by default.

The subsequent node-local follow-up was authorized for commit on December 1:

- `8948c60`: node-local telemetry/step publishing, private forwarding, bounded archive recovery and coordinated finalization.
- `7bfa477`: source-processing silence handling and one-second initial inference wait.
- `c64a833`: independent two-second incident polling and its faster-notification regression.

All three follow-up implementation signatures were verified. Their accompanying
documentation commit records the updated handoff and explains the separate GPU,
login-node and Mac localhost ports. The existing 265 Python/PostgreSQL and 30
production-browser checks and real GPU evidence remain the validation checkpoint;
full suites and GPU jobs were not repeated solely to commit unchanged code.
Ruff/formatting and diff whitespace checks pass at commit time. Private state
and unrelated `tmp/` files remain outside Git. No push was requested.

The earlier accompanying documentation commit records the current evidence and recovery
runbooks. The combined tree retains the prior 254-test PostgreSQL result, 30-test
production-browser checkpoint and successful fresh hardware demo. Commit-time
Ruff/formatting and whitespace checks pass; long suites and GPU experiments were
not rerun solely to record unchanged implementation. No push or public deployment
was requested. Remaining manual setup is SMTP sender credentials/inbox validation
if email is desired, plus browser/macOS notification permission for native alerts.

## Working agreement and continuation prompt

Every feature must update this document's current state, checks, limitations and next steps before completion. Keep detailed procedures in linked runbooks. Never commit without explicit approval for the reviewed scope; messages must describe concrete changes. No co-author, AI attribution or generated-by trailers. Split work into reviewable commits. Do not push, merge, publish or amend without authorization. Preserve unrelated `tmp/` user materials and existing private state.

Suggested continuation instruction:

> Read AGENTS.md and docs/project-info.md, inspect git status and recent commits, then implement the first unfinished item in Required next work. Preserve local state, distinguish historical detections from current alerts, update the handoff after the feature, run appropriate checks and leave changes uncommitted until I explicitly approve committing them.

## Feature history and references

- December 1 team documentation: added a complete operator guide for a fresh
  laptop/account and repeated demos, linked from the README, plain-language
  explanation and contention runbook. Commands were checked against the current
  CLI, Compose services and launcher. All 13 shell blocks pass Bash syntax
  checks; relative links/heading anchors, credential CLI options, Compose config
  and the tracked-source upload archive were validated. No fresh cluster
  allocation, server provisioning, OS notification
  or SMTP delivery test was performed for this documentation-only update.
  Schema, model and application behavior are unchanged.

- December 1 node-side live delivery: moved recording/journals/publishing onto each allocated node; verified private compute-to-login SSH forwarding, global rank placement, token-free closed archives, automatic bounded recovery and coordinated finalization. The one-command launcher prints the dashboard/run ID and passes its mode explicitly through tmux. Confirmed lifecycle expiry now distinguishes active processing from actual silence. Current acceptance results are recorded above; schema/model/wire versions remain unchanged; implementation is committed in `8948c60`, `7bfa477` and `c64a833`.

- December 1 training-job demo/email: clarified workload-lifetime scope and added a plain-language guide plus Ashish's explanation preference to the personal commit-review skill. Added bounded live distributed training/RDMA contention/recovery, optional disabled TLS SMTP and schema 0009 receipts/retries. Hardware experiments exposed and fixed shared-file sync delay, late-step inference finalization and premature suspicion expiry at batch boundaries. No labels, input measurements or model thresholds were overridden. Exact hardware/notification results and verification are recorded above; SMTP inbox/OS delivery and production accuracy remain unqualified.

- December 1 live-data recovery: previous workload had finished; started bounded real GPU workload `178232` on g2/g4, verified advancing measurements/saved-model outputs and primary-dashboard graphs. Fixed sole-source GPU-read-error batching without inventing metrics/context; reconciled prior run `178202` through authenticated `stopped` finalization (11,053 samples/60,000 steps, zero pending/losses). All 241 Python/PostgreSQL tests pass; real desktop/phone QA passed. Allocation ends by 17:39:45 Pacific; no permanent collector or new backend/schema/model/UI source changes.

- December 1 UI priority correction: restored **Live GPU & ML** as the default, with GPU/IB/training graphs, model evidence, incident alerts and allocation coverage. Moved scheduler inventory to a secondary **All nodes** navigation view, fetched on demand. Primary dashboard panels and model alert monitoring remain mounted while that view is open. Added navigation/default-view regression coverage; all 30 production-container browser tests, TypeScript, Prettier and the console production build pass. The first navigation assertion targeted Recharts’ internal SVG wrapper, which resizes/unmounts while hidden; the regression now checks retained dashboard panels and the alert monitor. Real desktop/phone navigation checks passed. No backend, schema, collector or model behavior changed.

- December 1 scheduler implementation: added ordinary-account all-node/queue collection, a bounded restart-safe publisher, schema 0008 five-minute scheduler reports/statistics, scoped API and a default 70-node map/table with partition/state/search filters, availability/allocation trends and explicit GPU/model overlay coverage. Real login-host deployment polls independently of GPU allocations. Delivery-outage/restart recovered one queued snapshot with zero drops. Python/PostgreSQL and production-browser checks are recorded above; implementation is now committed in `864117c` (feed) and `3dc8b8f` (console).

- December 1 access exploration: corrected the overly broad administrator dependency. Ordinary `scontrol --json show nodes` returned 70 nodes / 45 GPU nodes / 57 configured GPUs; repeated reads changed load on 35 nodes and free RAM on 49 nodes. CPU/GPU allocations, states/reasons and our job CPU/RSS/I/O accounting are accessible. Another user’s live `sstat` was denied; tested public accounting did not populate GPU utilization/memory. Strict SSH to one idle node stopped at an unverified host key, so direct access remains untested rather than proven denied. Saved a private normalized 70-node table and revised [the rollout](cluster-rollout.md) around a scheduler collector requiring no GPU reservation or administrator account. No new collector/UI implementation, schema migration or remote mutation was performed in this exploration.

- December 1 follow-up: fixed chart polling that cleared and remounted graphs on every workspace timestamp update. Chart and status polls now run independently; pending/failed chart requests retain scoped last-good data, and archived charts do not poll on live clock changes. Memoized chart/timeline components reuse unchanged inputs. Added explicit allocation-only reporting-node/GPU coverage. Read-only Slurm recheck: `gpuqs` has 22 configured nodes/33 GPUs, partition QoS `gpu2nodes` is `node=2`. Detailed GPU/IB collection beyond authorized allocations remains unverified; the subsequent access exploration below establishes useful all-node scheduler data with no administrator privileges. Verified with all 27 production-container browser tests, TypeScript, Prettier, the production image build, and an 11-second real-data DOM/scroll/focus check. The user confirmed there is no known shared monitoring endpoint and no administrator access. Our own login-side scheduler collector can provide a cluster-wide view immediately with the present account; node-service installation is only an additional route to richer direct telemetry. See [cluster-wide rollout](cluster-rollout.md).

- December 1: replaced the default capture-first UI with an automatically refreshed cluster workspace; added bounded raw/rollup history, model evidence timeline, all-live-job alerts, protected evidence drill-down, schema 0007 retention and a workload-lifetime Slurm launcher. Live job `178202` delivers actual GPU/step measurements and saved-model outputs. Fixed bounded log resumption after the live gateway restart check exposed a startup failure; buffered delivery recovered without drops. Final checks: 228 PostgreSQL-suite tests and 25 production-container browser tests passed. See [run/retention/recovery instructions](live-workspace.md); final verification is recorded in the current checkpoint above. The workload/retention implementation is now committed in `ce621b5`; the live console is `3dc8b8f`.


- December 1: prioritized the core data → model → labels → UI → user-alert loop. Added independent selected-run alert banners and opt-in browser notifications with replay/freshness/duplicate safeguards; the new integration proof uses actual recorded measurements and saved-model outputs through recovered incident/API state. The selected-run feature is verified by 211 PostgreSQL tests and 21 production-container browser tests, plus the actual backend/UI acceptance run and the completed one-hour HPC audit. Browser OS delivery remains a user permission check.
- December 1: added managed raw segments, durable cursor-based retirement, free-space/quota failure handling, bounded signal-aware child logs and configurable finite demo duration. Short job `178148` delivered 558 samples/1,740 steps; final full suite 210 passed. One-hour job `178150` passed final outage/retention qualification: 14,396 samples/77,220 steps, zero loss, completed/released allocation, automatic reconciliation and private backup passed. Committed in `d817f8f`; the independent container runtime permission fix is `e4ada2b`. Both signatures were verified; neither commit was pushed.
- December 1: checked account/partition/cron feasibility; validated long GPU time requests without submission and completed collector-only job `178147` (150 measurements/16 batches). Saved raw/state/API reconciliation; documented finite job limits, preemption and unresolved site policy. No production code changed or broad test suite repeated.
- November 30: completed-step collection/storage/publishing and per-rank console evidence; last earlier checkpoint `a2d76ac`.
- November 30: saved-model verification, leased PostgreSQL inference worker and versioned predictions/read API in `d9231a9`; classification console panel in `4936f30`.
- November 30: bounded source health timelines, sustained detection/recovery evidence, aligned chart bands and node/time drill-down in `5649b73`; 164 Python/12 browser tests passing.
- November 30: durable incident lifecycle, ordered audit events, five/ten-minute model context, operator acknowledgement and incident console; 170 Python/14 browser tests passing. Committed in `fb78523` (backend) and `79604c7` (console).
- November 30: restored Mac backend and historical captures; implemented one-hour/256 MiB live outbound retention, crash-safe cleanup and allocation-lifetime collector mode. Private VM/VPN + SSH delivery validated by completed job `177516` (559 samples/1,226 steps); 194 PostgreSQL-suite tests passed. Outbound storage/lifetime work is committed in `d817f8f`, along with the later managed-recording follow-up. Administrator-supported always-on coverage remains pending.
- November 30: portable project handoff and repository instruction to update it after each feature. This documentation commit follows the three implementation commits above; all are local until separately pushed or transferred.

Detailed sources: [node-local operation](node-streaming.md), [plain-language guide](project-explained.md), [live hardware demo](contention-demo.md), [optional email](email-alerts.md), [implementation plan](implementation-plan.md), [backlog](implementation-backlog.md), [product direction and Aria research](product-direction.md), [development](development.md), [ingestion and worker](ingestion.md), [contracts](contracts.md), [React console](console.md), [Streamlit and migrations](monitoring.md), [HPC demo](hpc-demo.md), [model documentation](../model/README.md). Earlier checkpoint paragraphs in detailed runbooks are history; the current summary here and current code determine present status.
