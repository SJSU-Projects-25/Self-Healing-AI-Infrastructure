# LENS Implementation Backlog

UI priority correction: **Live GPU & ML** is the primary default view. The all-node scheduler map/table is a secondary **All nodes** navigation view; it supplements measured GPU data and model labels rather than replacing them. Existing GPU dashboard panels and model alert polling stay mounted across navigation. All 30 production-container browser tests, TypeScript/Prettier and the production build pass; actual desktop/phone navigation was verified.

Scheduler feed implemented December 1: ordinary login-side Slurm collection now publishes all 70 visible nodes, GPU/CPU allocations, reported load/free RAM, states/reasons and queue summaries. Schema 0008 stores five-minute scheduler summaries separately from GPU/model telemetry. The UI adds all-node map/table/search/partition/state filters and availability/allocation trends with honest detailed-collector coverage. A dedicated publisher runs without a GPU allocation; outage/restart recovery drained its queue with zero drops. Scheduler-driven transition alerts and richer per-node history remain next work. See [operation and recovery](cluster-rollout.md).

Current December 1 update: the default live cluster workspace, all-live-job in-app/browser alerts, workload-lifetime Slurm launcher and schema 0007 server retention/rollups are implemented. Ordinary raw keeps 24 hours (measurement and receipt age); five-minute summaries and critical Label 2/incident context have no automatic expiry. Live validation job `178202` reports GPU/step metrics and actual saved-model outputs. See [the current handoff](project-info.md) and [workspace operations](live-workspace.md) for checks and deployment state. Next work is operational/model qualification, site-supported continuous coverage and durable hosting; older status entries below describe their original slices.

December 1 polling/coverage follow-up: background refresh now retains mounted graphs and scoped last-good data; archives stay fixed while live status advances. All 27 production-container browser tests pass, including slow/error polling and scroll/focus checks. The UI explicitly labels allocation coverage. Full-cluster direct GPU telemetry is **not deployed**: the account's GPU partition QoS caps allocation at two nodes. Follow-up exploration established useful cluster-wide **scheduler** monitoring with ordinary access: 70 visible nodes, configured/allocated resources, load/free RAM and state/reason fields. Ashish has no administrator account or known shared metrics endpoint. The login-side scheduler feed and all-node view are now deployed; richer direct GPU/IB access, durable hosting and qualified multi-GPU/job mapping remain separate work. See [cluster rollout](cluster-rollout.md).

Date: November 30, 2026. Architecture status: approved to begin implementation. Commits require separate explicit approval. See [the system design](implementation-plan.md) for data semantics and operational policies.

Each numbered item is a reviewable work package. Some packages intentionally contain more than one commit: contracts, behavior, and integration should remain easy to review. Commit messages below are proposed messages, not a claim that implementation exists. Update this file with actual status, validation evidence, and commit IDs as work completes.

## 1 Planning baseline

Status: initial planning baseline is present in commit `2ecdbe9`; implementation progress follows below.

- Commit: `docs: define LENS architecture and implementation backlog`.
- Deliverables: this backlog and the architecture, decisions, contracts, deployment constraints, and release gates.
- Acceptance: user can approve the proposed stack and delivery sequence before coding.

## 2 Reproducible development and model baseline

Dependencies: architecture approval.

Status: completed in commit `8f56388`. The locked environment, developer commands, trusted-model manifest, small regression fixture, and non-root development container are present. At that checkpoint, all 46 tests passed locally and in a Linux amd64 container. Full replay also passed in both environments: 946 healthy and 494 contention predictions, with all 1,440 sample identities preserved through conversion of its 72 batches and repeated imports. See [development commands](development.md).

- Commit: `build: add locked Python environments and developer checks`.
- Add package metadata and separate dependency groups for collector/publisher, API, inference, dashboard, testing, and model training. Preserve the verified model runtime; lock resolved transitive versions.
- Add focused lint/format/test commands, a minimal root ignore file, and a safe environment example. Keep `tmp/` user materials untouched and untracked.
- Commit: `test: capture legacy replay and model compatibility baseline`.
- Add a small deterministic fixture and reference model/feature manifest. Keep artifact hashes separate from test predictions so tests detect meaningful behavioral changes.
- Acceptance: a clean local environment loads the trusted model, passes existing tests, and reproduces the documented job 90538 replay. Full data replay is a separate explicit check.

## 3 Recover the canonical HPC experiment

Dependencies: architecture approval and Madhu's deployed workload/scripts.

Status: awaiting the missing canonical instrumented workload; no Slurm behavior has been changed. Recorded experiments support local implementation in the meantime.

- Commit: `fix(hpc): reconcile live runner paths and version experiment workload`.
- Recover the missing instrumented DDP workload; make the checked-in submission script call the correct runner. Preserve experiment semantics and native CUDA/NCCL/IB integration.
- Commit: `fix(hpc): validate prerequisites and preserve workload exit status`.
- Add preflight for paths, writable shared output, model comparison environment if enabled, IB tools, and workload arguments. Make failed required processes visible; preserve Slurm/workload failure codes through cleanup and timeouts.
- Acceptance: shell/Python syntax checks pass; one documented checkout and setup path contains every dependency; a short allocated job produces completed-step timestamps and per-node telemetry. No extra GPUs are reserved for monitoring.
- Unblocked alternative: use recorded replay while waiting for recovered files or HPC scheduling.

## 4 Version the ingestion contract

Dependencies: package baseline. HPC recovery is not required for local work.

Status: completed in commit `8f56388`. `telemetry-v1`, strict parsing, source/sample identity, quality reasons, semantic hashing, receipt validation, JSON Schema, and a model-independent `health-v1` adapter/CLI are covered by tests. Unknown historical GPU identity requires an explicit assumption; unknown step observation time stays flagged. The ingestion package additionally bounds batch sequences to signed 64-bit storage. See [the contract](contracts.md).

- Commit: `feat(contracts): define versioned telemetry batches and identities`.
- Specify the envelope/sample/step schemas, stable identities, UTC time precision, null/quality handling, canonical semantic hash, request limits, receipt response, and job lifecycle metadata.
- Commit: `feat(replay): adapt legacy batches to the ingestion contract`.
- Add a deterministic adapter for `health-v1` and recorded telemetry. Preserve node/GPU identity and completed-step observation time. Replay mode must be explicit and must not create live notifications for historical runs.
- Acceptance: fixtures cover repeated content, changed content under the same identity, duplicate JSON keys, non-finite values, missing metrics, unsupported schemas, and size limits. Publish contract examples and compatibility rules in `docs/contracts.md`.

## 5 PostgreSQL storage and ingestion API

Dependencies: contract.

Status: completed in commit `608c34f`. PostgreSQL migrations create runs, hashed/scoped/revocable publisher credentials, and the durable batch inbox. The authenticated API returns receipts only after commit, treats identical retries as duplicates, rejects conflicts, and exposes liveness/readiness. A local Compose stack and native admin commands are documented in [local ingestion](ingestion.md). At that checkpoint, the full Linux amd64 suite passed all 77 tests against PostgreSQL 18. Real HTTP replay stored all 72 batches and 1,440 samples. A real database stop/restart returned retryable failures during the outage and recovered the original receipt afterward. Sample normalization and queries are added in package 6; inference remains subsequent work.

- Commit: `feat(storage): add PostgreSQL schema and versioned migrations`.
- Add runs, immutable batch receipts, durable processing state, model metadata, and required uniqueness constraints. Add derived tables when their consumer is implemented rather than designing unused repositories.
- Commit: `feat(api): persist authenticated telemetry batches idempotently`.
- Add scoped publisher authentication, validation, atomic insert/pending state, matching receipts, conflict behavior, and health endpoints. Never run inference in the request.
- Acceptance: real PostgreSQL integration tests verify durable acknowledgements, duplicates, conflicts, rollback, and database-down behavior. A timeout after server commit is safe to retry. No unauthenticated production ingestion route exists.

## 6 First containerized vertical slice

Dependencies: storage/API and replay adapter.

Status: completed. Sample storage and read APIs are in commit `05f2016`; the Streamlit workspace, containers, and setup documentation accompany this backlog update. Indexed sample storage is committed atomically with each raw batch and backfilled by migration `0002_telemetry_queries`. Separate cluster-scoped reader credentials protect run/detail/telemetry/series queries. Keyset pagination fixes an ingestion snapshot; bounded series preserve extrema and full-window statistics. The containerized Streamlit monitoring workspace adds run/node/GPU/time filters, opt-in refresh, source freshness, replay and quality labels, and five Plotly charts while retaining the recorded explorer. Setup and offline migration steps are in [monitoring](monitoring.md).

Validation: all 98 tests pass in a Linux amd64 image against disposable PostgreSQL 18; local checks pass 69 tests and explicitly skip the 29 PostgreSQL tests without its test URL. Coverage includes role/cluster isolation, revocation, late-arrival pagination, multi-source chart budgets, quality-aware statistics, sample conflict rollback, backfill, and failed-migration rollback. The existing local database was privately backed up and migrated; all 72 recorded batches and 1,440 samples remain queryable. AppTest rendered all five charts from the real API both natively and inside the dashboard container. The local schema matches the final models. Inference, lifecycle/end status, incidents, and live HPC forwarding remain later work.

- Commit: `build(containers): add API and PostgreSQL development stack`.
- Add app image, PostgreSQL service, persistent volume, one-shot migrations, health checks, and test/replay profiles. Pin supported image versions; record digests for releases.
- Commit: `feat(dashboard): chart ingested replay telemetry through the API`.
- Add bounded telemetry query and a minimal Streamlit live-data view. Preserve the existing recorded dashboard.
- Acceptance: one documented Compose workflow starts a clean stack, accepts a known replay batch, survives service restart, and shows stored measurements. This is the first demonstration milestone; advanced inference and UI do not block it.

## 7 Reliable lightweight batch production

Dependencies: contract; recovered HPC scripts for live acceptance.

Status: model-independent CSV batching is committed in `3b418b5`; the finite HPC demo is in `b25f429`. Complete-record cursors, durable sample/outbox state, atomic batch files, source/session identities, late-source batches, explicit missing sources, conflict checks, and a final partial-window flush are tested. The finite HPC demo delivered 556 unique samples from two P100 nodes; see [the demo runbook](hpc-demo.md). November 30 follow-up (uncommitted): shared live outbox retirement and one-hour/256 MiB outbound retention now cover telemetry and completed-step batches; standard node runner collects for workload lifetime and preserves child failure/signal status. Fresh job `177516` delivered 559 samples and 1,226 steps with no drops/pending batches and completed successfully. Full suite: 194 tests passed against PostgreSQL. December 1 follow-up adds opt-in segmented raw recordings, durable cursor-based retirement, explicit 64 MiB/16-segment per-stream limits, free-space failure handling and bounded child logs. Wrapper monitoring stops training when collection fails. All 210 PostgreSQL-suite tests pass; real job `178148` delivered 558 samples/1,740 steps with complete sequence continuity and no drops. One-hour job `178150` and its final audit passed: 14,396 samples/77,220 steps, zero loss or pending/failed work, full sequence continuity, recovered two-minute route outage and successful GPU release. Broader lifecycle/coverage qualification, completed-run archive retention, production storage placement and long-run scaling remain open.

- Commit: `refactor(collection): separate batch production from model inference`.
- Reuse the current reader/batcher without making payload production depend on model loading. Keep local comparison predictions optional. Introduce bounded incremental reading and stable manifest/session identities.
- Commit: `fix(collection): persist batch progress and publish completed files atomically`.
- Handle complete CSV records, crash reconciliation, source replacement/truncation, stable sequences, atomic writes, multi-GPU identity, and bounded resources.
- Commit: `fix(collection): handle late sources and flush final telemetry windows`.
- Add grace/closure policy, missing-source quality, historical corrections, lifecycle completion, and orderly final flush.
- Acceptance: append-driven tests recover every input sample exactly once by identity across restarts, including the previously omitted final rows; partial writes never become publishable; delayed nodes remain visible. Verify shared-filesystem behavior in HPC separately.

## 8 HTTPS publisher and outage recovery

Dependencies: API, contract, completed batch files.

Status: first delivery slice is committed in `2978a8e`, with the reply-loss PostgreSQL integration test in `3b418b5`. The native CLI and minimal non-root image verify durable receipts, retain a local acknowledgement ledger, refuse redirects and non-HTTPS remote endpoints, guard against concurrent state writers, and retry transient failures without deleting inputs. A temporary, explicitly approved Cloudflare tunnel carried 29 real HPC batches to the local API. Gateway restart did not duplicate data; a PostgreSQL integration test covers losing a reply after commit. November 30 follow-up (uncommitted): the opt-in rolling gateway removes acknowledged payloads/journal records durably, expires oldest pending data after one hour or at the 256 MiB retained budget, preserves sequence/cursors and loss statistics across restart, and backs off while ingestion/expiry continue. Lost-reply and crash recovery have real-PostgreSQL/unit coverage. Private reverse SSH delivery to the restored Mac backend passed a fresh two-node test; no public ingress is active. Gateway can explicitly follow allocation completion; the supplied smoke demo remains three minutes. Managed raw rotation/child-log bounds are implemented in the December 1 follow-up; completed-run archive retention, automatic quarantine, fair multi-run scheduling, dedicated server loss reporting and permission for a persistent gateway service remain open.

- Commit: `feat(publisher): forward completed batches with durable receipts`.
- Add native CLI and small container entry point, token-file support, TLS verification, receipt matching, SQLite acknowledgement ledger, and a single-publisher guard.
- Commit: `feat(publisher): add retries backlog limits and failure visibility`.
- Implement retry/backoff policy, auth pause, payload quarantine, fair run scheduling, retention, disk-budget backpressure, and status reporting.
- Acceptance: stop the API, restart the publisher, drop the HTTP acknowledgement after commit, and replay files. Stored sample/batch identities remain unique; no pending file is removed before a valid durable receipt.
- Live gate: verify approved host, shared path, endpoint access, and publisher lifetime. Provide an SSH-pull mode if the approved route requires it.

## 9 Causal features and corrected model candidate

Dependencies: baseline and contract. Can proceed against stored replay independently of live transport.

Completed-step foundation: recorder committed in `3a9f30f`, storage and scoped queries in `da55163`, and journal/Slurm delivery in `08d26b0`; the console integration and verification record accompany this checkpoint. An opt-in standard-library recorder surrounds completed DDP iterations on every rank; a durable JSONL journal forwards `training-progress-v1` batches independently of poller samples. Migration `0004_training_progress` indexes unique session/rank/step events atomically with receipts. Bounded investigation queries exclude warmup/clock-discontinuity events, retain completion-time causality, and expose per-rank durations and measured-step processing rates. The console aligns this evidence with GPU/port charts and supports progress-only captures. Fresh job `177015` reconciled all 1,852 raw event IDs and 558 samples; no GPUs remain allocated. Validation: 148 Python tests pass plus the known upstream manifest failure, and nine browser tests pass. This is not completion of the model/causal-feature package below: backward feature joins, collective/input phase timing, overhead measurements, independent slowdown scenarios and candidate model evaluation remain open.

- Commit: `refactor(features): share versioned causal transformations`.
- Extract shared training/replay/inference feature code. Correct run/session boundaries, backward step joins, predecessor handling, rolling windows with jitter/gaps, and quality eligibility. Preserve IB feature units.
- Commit: `fix(model): evaluate corrected features with complete job grouping`.
- Group all nodes from the same experiment together, keep markers out of inputs, and separate threshold tuning from held-out evaluation. Retrain a candidate if feature semantics change.
- Acceptance: future rows cannot change earlier feature values; incremental and reference features agree under the defined semantics; missing critical inputs prevent misleading healthy results. Publish legacy-versus-corrected evaluation and a versioned model manifest before promoting the candidate.
- Dependency note: coordinating a candidate artifact with Saim does not block raw ingestion or the dashboard.

## 10 Durable inference worker

Dependencies: storage, corrected feature implementation, approved model bundle.

First saved-model slice: committed in `d9231a9` (backend) and `4936f30` (console). A checksummed serving manifest pins Saim's current retrained artifact, its 53 inputs and threshold separately from the unchanged historical manifest. A non-root worker leases runs, retries bounded failures, fences stale commits, maintains bounded source history and stores idempotent class probabilities or explicit warming-up/unavailable/unsupported/late statuses. Reader-scoped prediction queries and the console expose results and queue state. Revision `0005_inference_worker` supports regeneration from raw batches after rollback. Recorded Label 2 run `90538` produced 826 healthy and 480 contention classifications, with 120 warmup and 14 unavailable observations; fresh-capture `177015` produced 222 eligible healthy classifications. These are actual saved-model outputs, not incident alerts or a new independent accuracy evaluation. Live backward step adaptation and replay proxies are experimental. Historical recomputation, model promotion, sustained-load/latency evaluation, incident transitions and demo controls remain open. The updated bounded-loss HPC retention requirement is planned, not implemented in this slice.

- Commit: `feat(processing): claim and retry persisted batches safely`.
- Add leases/fencing, per-run ordering, bounded attempts, failed-work visibility, and idempotent derived storage. Load a trusted bundle once per worker and cap model threads for the host.
- Commit: `feat(processing): recover history and handle sequence gaps`.
- Rebuild rolling context/checkpoints after restart, implement bounded gap waiting, and separate historical correction/recomputation from current incident state.
- Acceptance: kill the worker before and after derived writes, expire a claim, repeat batches, and deliver adjacent batches out of order. Checkpoints, predictions, and processing state remain consistent; processing stays outside HTTP requests.

## 11 Incident state and application alerts

November 30 implementation checkpoint: `0006_incident_lifecycle` and the optional incident worker now persist stable per-source incident IDs, policy/model provenance, transactional cursors/state/events, five-second confirmation/recovery, interrupted/stale/dismissed evidence, five/ten-minute model context, and operator-only acknowledgement. The console polls the durable in-app inbox and exposes transition/evidence history. Six PostgreSQL and two browser cases cover lifecycle, crash/restart, concurrency, role boundaries and UI protections; the full suite passes 170 Python/14 browser tests. Real Label 2 evidence yields two recovered incidents/six events without modifying the 3,111 model records. External notification channels, independent policy evaluation, user identity, incident retention and the controlled replay demo remain pending. This slice is committed in `fb78523` (backend) and `79604c7` (console); see [the current handoff](project-info.md).

December 1 core-delivery follow-up: user selected in-app banner plus browser notifications. The new banner independently monitors the selected run across all nodes using server time, even with paused/filtered charts. User opt-in browser delivery handles fresh confirmation/recovery with initial-baseline, replay, stale/future and duplicate/reload suppression. Existing persisted incidents supply stable identities; no server channel, new schema or model change is required. A new PostgreSQL test feeds actual recorded measurements through the public API, saved model and recovered incident query without overriding labels; 211 Python tests pass. Browser tests cover notification behavior with a substituted native API. Core local selected-run delivery is implemented; production accuracy, open-tab/OS permission limits, later always-on deployment remain explicit gates; the one-hour final audit has passed. See [alert use](console.md#live-run-alerts).

Dependencies: ordered predictions and quality state.

- Commit: `fix(incidents): require causal consecutive contention evidence`.
- Implement candidate/confirmed/resolved state, stable IDs, actual confirmation time, strict class continuity, gaps, warmup, and separate data freshness.
- Commit: `feat(alerts): persist deduplicated incident notifications`.
- Persist one in-application confirmation/resolution intent per transition. Preserve unresolved state when data becomes stale; close ended monitoring with a truthful reason.
- Acceptance: alternating pause/contention never satisfies a contention streak; pauses stay informational; the sixth qualifying healthy sample can resolve according to the configured rule; restart/replay cannot duplicate a transition. External notifications remain optional.

## 12 Complete the operator investigation experience

Dependencies: query API; incident pages depend on incident state.

Device-context follow-up: `d766006` adds `telemetry-v2`, optional producer opt-in, model/UUID collection, migration `0003_gpu_context`, immutable context projection and matched memory ratios while preserving v1 hashes. The accompanying inventory UI reports identity/capacity changes and historical unknowns. Validation: 132 Python tests pass against disposable PostgreSQL with the same pre-existing upstream model-manifest failure; all eight browser tests pass. Production API/console images and formatting/type checks pass. The separate real `hpc-demo-176952-capacity-replay` preserves all 556 source observations and reports 12 GiB capacity and 16.6% peak matched memory use per GPU; the original run is unchanged. Updated poller identity collection still needs a fresh hardware run. Scheduler ownership, lifecycle and full allocation inventory remain open; the next diagnosis slice is causally timestamped per-rank training progress, with the existing missing canonical workload constraint retained.

Status: the investigation API is committed in `c04aecc` and the React/Next.js console in `2db2128`, following the request to prioritize platform engineers and cluster operators. The Streamlit time-bound fix is in `04dab0e`. It retains Streamlit for research and reuses FastAPI/PostgreSQL. The console opens saved captures, aligns and filters node activity, scopes statistics to selected intervals, normalizes packet/wait counters by polling time, exposes evidence and measurement gaps, and exports an investigation snapshot. A bounded, reader-scoped investigation endpoint supplies quality-aware statistics and explicit observation rules; it does not claim model incidents or causal network attribution. See [console setup](console.md) and [product research and remaining gates](product-direction.md). Incident probabilities, publisher backlog, whole-cluster inventory, scheduler lifecycle and remediation remain future work. The original Streamlit work items below are retained as capability references, with investigation UI work now directed to React.

- Commit: `feat(dashboard): add run freshness and incident overview`.
- Add live/recorded modes, run/node/GPU filtering, source freshness, processing lag, publisher backlog, and open incident cards.
- Commit: `feat(dashboard): add linked telemetry and incident evidence views`.
- Reuse Plotly charts, show model probabilities, source quality, evidence, recovery, and separate measurement/receipt times. Add bounded API downsampling and refresh-aware caching.
- Commit: `fix(dashboard): discover nested recorded experiments`.
- Preserve label comparison and marker overlays while clearly distinguishing ground truth from predictions.
- Acceptance: exercise empty/loading/stale/error/ended states, nested experiments, live updates, and one full healthy-contention-recovery story. Capture a reviewed wireframe before substantial UI styling.

## 13 Release containers and continuous checks

Dependencies: develop incrementally from the first container slice; complete before cloud release.

- Commit: `build(containers): package worker dashboard and operations profiles`.
- Add worker/dashboard/proxy and one-shot backup/restore/model-training workflows, secret mounts, non-root app users, model read-only mounts, resource limits, and release tags.
- Commit: `ci: validate PostgreSQL workflows and release images`.
- Add lint, focused types, unit tests, real PostgreSQL integration, small replay/recovery tests, image builds, and dependency/image checks. Pin CI actions appropriately.
- Acceptance: CI needs no HPC/cloud credentials; external runtime state survives container replacement; amd64 release images pass a smoke test. Use native collector execution unless HPC container support is verified.

## 14 Approved AWS deployment and recovery

Dependencies: local acceptance, account inventory, hostname/TLS route, approved spending limit.

- Commit: `infra: define budget-conscious AWS deployment`.
- Add a small Terraform plan for the selected existing/new resources, private encrypted backup storage, scoped IAM, restrictive networking, and deployment outputs. Keep remote state protected; provision its backend deliberately if needed.
- Commit: `ops: document deploy backup restore and rollback`.
- Add Compose production configuration, release/migration commands, off-host backup retention, restore drill, budget tracking, and cleanup inventory.
- Acceptance: review the resource/cost plan before apply; verify actual Free Tier/credits; deploy pinned images; restore to a clean database; replay a known batch; rotate a token; test rollback. A resize has its own estimate and approval.
- Alternative: keep the full application local until a viable AWS footprint is approved. This preserves the same application contracts and images.

## 15 Independent validation and demo freeze

Dependencies: complete external flow and available HPC slots.

Required demo capability, added November 30: provide a controlled healthy → Label 2 contention → recovery replay through the actual ingestion, queue, feature/model worker and incident pipeline. This is part of the minimum end-to-end delivery, not an optional visual enhancement. Qualify verified recorded telemetry against the pinned model; expected labels must never force outputs. Add Start/Pause/Resume/Stop/Reset controls with a visible Demo label, unique run identity, original-time playback and scenario provenance. Prime preceding healthy history before declaring readiness. Show probabilities and separately timed demo confirmation/recovery alerts; ordinary replay and production notification/remediation policies stay isolated. Measure trigger-to-prediction and confirmation latency, and verify retries or restart do not duplicate predictions/incidents. Recorded playback must work without an HPC allocation. The controls and worker integration are planned, not implemented.

- Commit: `test(e2e): cover live delivery and recovery scenarios`.
- Add representative replay scenarios and deterministic failure drills; keep fresh HPC runs and full evaluations as explicit validation jobs.
- Commit: `docs: record system evaluation and demo runbook`.
- Record new healthy, pause, and contention experiments; event metrics, latency, overhead, resource consumption, recovery, and limitations; exact setup and demo commands; architecture image; selected incident evidence.
- Acceptance: one independent contention episode is confirmed and resolved with evidence; healthy/pause experiments meet the agreed false-alert criterion; outage recovery preserves identities and stale state; the demo also runs from recorded data when HPC is unavailable.
- Target: stable recording build by December 6, deliverables December 7, and expo preparation through December 10. Cut optional channels, styling, and scaling additions before cutting recovery correctness.

## 16 Dependency sequence

```text
Design approval
  -> development baseline -> contract -> PostgreSQL/API -> containerized replay/chart
  -> HPC recovery -> reliable batch producer -> publisher -> live external delivery
  -> causal features/model -> durable inference -> incidents -> full dashboard
  -> complete release checks -> approved AWS plan -> deployment and restore drill
  -> independent evaluation -> recording freeze and expo handoff
```

These are dependency tracks, not instructions to use parallel agents. Local API/storage work can advance while HPC files are recovered. Raw charts can be demonstrated while a corrected model is evaluated. Introduce the worker only after the persisted batch contract is stable.

## 17 Commit and review policy

Keep each commit focused on one observable capability or fix; separate broad mechanical moves from behavior changes. Run checks appropriate to the changed surface before committing and record material validation in the commit/PR description. Maintain passing migrations and a runnable documented path at every integration checkpoint.

Before each Git commit, present the concrete changes, validation results, and proposed message, and wait for the user's explicit approval. Approval of implementation, the architecture, or a previous commit is not approval for the next commit. Use concise, factual messages describing the actual change, without promotional language, generic filler, or unsolicited AI attribution. Conventional Commit prefixes are optional when they clarify the change. Split a package if its diff is no longer understandable independently. Stage explicit task files, inspect the staged diff, and preserve unrelated changes. Do not silently amend published work, push, merge, or deploy infrastructure as part of a local code commit. Link completed work to its actual commit ID here or in the project tracker.

Proposed coordination: Ashish owns application/deployment integration, Madhu supplies canonical HPC scripts and helps validate live collection, and Saim reviews feature/model changes and independent evaluation. These assignments need team agreement; they are not instructions sent to teammates.

November 30 review checkpoint: source health timelines and scoped sustained detection summaries now use the saved predictions. Contention/pause periods shade GPU, node-port and completed-step charts; issue cards expose node, first/last observation, duration, observation count, recovery evidence and replay proxy provenance. Real Label 2 data produces two recovered source detections, not 480 incidents. The reader-scoped health endpoint computes bounded SQL projections under a consistent snapshot. Three new PostgreSQL tests cover sustained evidence, gaps, collector restarts, recovery, freshness and authorization; two browser tests cover charts, filtering and unknown errors. These are **read-time window-scoped detections**, not persisted incident transitions or delivered notifications. Durable incident identity/state, 5/10-minute context, acknowledgement and the controlled demo remain required next steps. This checkpoint is committed in `5649b73`. See [the current project handoff](project-info.md) for the consolidated state and continuation steps.


## December 1 workload-scoped monitoring and live demo follow-up

The user clarified the scope: collection follows useful GPU training jobs; no
24/7 GPU reservation is required. Arbitrary job dependency diagnosis is outside
the current communication-pattern classifier. See [the simple explanation](project-explained.md).

Optional TLS SMTP delivery and schema 0009 add durable per-event/recipient
receipts, bounded retries and live/replay/freshness/cluster isolation. Delivery
is disabled until private sender credentials are supplied. The requested
recipient is in ignored local configuration. See [email setup](email-alerts.md).

The finite two-node [hardware demo](contention-demo.md) now runs training,
rate-limited RDMA competition and recovery through real ingestion/model/incident
processing. Initial run 178237 failed on a bootstrap-port collision (fixed and
tested). Run 178238 produced real Label 2 predictions and a browser-handler
alert, but shared-filesystem step-delivery lag prevented reliable incident
recovery. Periodic source sync and bounded missing-step deferral fix that timing
path; the final verification and exact results are in [the current handoff](project-info.md).
No thresholds or measured values are overridden. Recorded-demo playback controls,
independent model qualification and production notification delivery remain
separate work.

Final fresh hardware acceptance: `178252` completed naturally with 1,102 samples,
25,678 steps, 363 actual contention outputs, two confirmed-then-recovered incidents
and exactly two confirmation/two recovery browser-handler events. All 254
Python/PostgreSQL tests pass. SMTP remains disabled as requested. Source/queue
fixes improve compatibility, but transport tails (~35.7s observed) and transient
stale/confirmed lifecycle noise remain latency/UX qualification work; no instant
or production accuracy guarantee is established.


## December 1 local commit checkpoint

The workload/retention implementation is `ce621b5`, scheduler feed `864117c`,
live console `3dc8b8f`, delivery/incident fixes `6e4983d`, finite hardware demo
`539e0fe` and optional email `73e53ea`. All six implementation commits are signed
and signature-verified; the accompanying documentation commit records the final
handoff. Nothing was pushed. The user-level plain-language skill preference and
ignored private credentials, runtime state and demo artifacts are outside Git.


## Node-local live delivery and latency follow-up

The one-command workload launcher now reads/publishes from compute-node local
disk through a verified private SSH path, with per-node bounded buffering,
closed-archive recovery and coordinated finalization. The live path bypasses
shared-file visibility delay. Automatic Slurm requeue is disabled pending
qualification; missing outcomes do not become successful completion. Tests
cover retry receipts, unsafe archive rejection, cursor relocation and original
batch identity preservation through repeated recovery.

Incident expiry now separates continued processing from actual silence.
Inference's initial queue wait is one second and alert polling two seconds;
missing-step deferral and evidence-duration thresholds remain intact. All 265
Python/PostgreSQL tests, all 30 production-console browser tests, TypeScript,
Prettier, builds and lint/format checks pass. The latest real timing and final
reconciliation are in [the current handoff](project-info.md) and
[node-local operation](node-streaming.md). Further work is multi-run timing,
overhead and forced-loss/outage qualification rather than additional UI features.


Latest acceptance `178311`: 1,104 samples/25,818 steps, 603 healthy/361
actual contention outputs, two recovered incidents and four deduplicated browser
handler events. Confirmation 13.7s/recovery 14.4s; rendered-source P95
7.3s with a 15.7s outlier. All queues drained and GPUs released. The
20s confirmation target passed on the faster build; universal update timing and
production accuracy remain unqualified. This follow-up is committed locally as recorded below.


Node-local follow-up commits: `8948c60` (transport/recovery), `7bfa477`
(processing/lifecycle timing) and `c64a833` (independent alert polling). All
implementation signatures were verified. The accompanying documentation commit
updates the handoff and localhost forwarding explanation. Nothing was pushed;
private credentials/evidence and unrelated `tmp/` materials remain outside Git.
