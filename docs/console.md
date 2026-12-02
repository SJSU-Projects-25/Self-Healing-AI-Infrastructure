# React investigation console

The console at <http://127.0.0.1:3000> opens a live cluster workspace automatically: current authorized GPU coverage, aligned GPU/memory/network/step graphs, model evidence and alerts across observed live jobs. The primary **Live GPU & ML** view shows actual GPU/model data; **All nodes** is secondary scheduler inventory with queue/capacity trends. **History & evidence** shows five-minute summaries and preserved critical windows; **Job investigations** keeps the original run-scoped workflow. Read [live workspace, collection and retention](live-workspace.md) for current behavior and limits. The [product direction](product-direction.md) explains the audience and release gates.

## Run locally

Start the existing API/database and provision the separate `secrets/reader_token` as described in [monitoring setup](monitoring.md). Then:

```bash
cd console
npm ci
cp .env.example .env.local
npm run dev
```

`.env.local` holds the API address and reader-token file path, never a browser token. `LENS_API_URL` and `LENS_READER_TOKEN_FILE` are server-only runtime variables. API requests from the browser go through a read-only route allowlist, and the token is added only on the server. The local API proxy rejects non-loopback Host headers. A future hosted deployment needs authentication and an explicit host policy; do not expose this frontend using the demo API tunnel.

## Run with Compose

From the repository root, with Docker running and the existing secrets retained:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion --profile console up --build -d --wait console
```

The `console` profile builds a pinned Node image, creates a standalone production build, and runs the console without root. Only loopback port 3000 is published. The image receives the reader secret at runtime and has no database credentials or model artifact. Native and container servers cannot both occupy port 3000; stop the native dev server first. Streamlit remains available independently on port 8501. The Cloudflare demo tunnel continues to target only the API on port 8000.

## Investigation workflow

- Open **Job investigations** or a workspace evidence link, then choose a job capture. Saved mode uses its observed measurement range, bounded to the most recent 24 hours for a longer recording. Follow live is an explicit five-second refresh mode using server time. Stale data never implies that a scheduler job ended.
- Compare GPU kernel activity on the same timestamps. The navigator and chart drag select an interval; filters and all statistics then use that interval. Reset view restores the full available capture window.
- Use the activity map and node table to isolate a source. Return the node selector to all nodes to compare peers in the same selected interval.
- Open an observation to inspect the actual evidence and suggested checks. Available time-based findings can zoom directly to their evidence interval. Escape closes the drawer; keyboard focus remains inside it while open.
- Inspect packet and wait rates alongside activity. One GPU channel per node represents the port, avoiding cross-GPU summation. Shared-port traffic is not exclusively attributable to this job.
- Open Instrumentation to see per-metric eligible-observation coverage and the missing context needed for capacity, training and fabric diagnosis. Missing completed-step timing is a measurement gap, not a zero-duration step.
- Its observed GPU inventory shows recorded model/UUID, capacity range and peak matched memory use. Multiple identities or capacity changes stay visible. Historical uploads without context show unknown values, independently of GPU activity coverage.
- Export evidence to download the selected run metadata, query snapshot, window, source summaries and observations as JSON. No reader/publisher credential is included.

## Live run alerts

Select a live job capture and use **Enable browser alerts** in the banner above
the chart filters. Allow the browser's notification prompt and enable that
browser's notifications in macOS if needed. Permission is requested only from
this button; rejected or unavailable permission leaves in-app alerts working.
**Pause browser alerts** disables local browser delivery. The preference is
remembered locally when browser storage is available. No reader token enters
the browser or notification content.

The banner monitors the **selected run across all nodes** every five seconds,
using server time. It operates in Overview, Job captures and Instrumentation,
even when Follow live is off or a chart/node/time filter is selected. Changing
the selected run switches monitoring. Confirmed incidents and recent recoveries
link to their source/evidence interval. Stale evidence and polling failures show
unknown recovery/state rather than a healthy conclusion; queued model outputs
and truncated incident pages remain explicit.

Browser delivery is for new confirmation/recovery transitions after an initial
successful baseline. Existing incidents still appear in the banner, but opening
or refreshing a tab does not resend them. Transition identity is incident ID,
phase and measurement time; the latest 200 seen keys persist locally. Repeated
polls and reloads do not resend the same phase. This is best-effort open-tab
notification, not a server acknowledgement/delivery ledger or a guarantee across
multiple tabs/devices. Native notification tags also use the stable phase key.

Only transitions of the current incident phase measured within 30 seconds of server time are eligible;
more than one second into the future is rejected. Recorded/replay runs suppress
all browser alerts, including artificially recent timestamps. Confirmation notifications and active banners
require confirmed evidence within ten seconds; silence cannot establish recovery.
Notifications are ordered by transition time, so an older recovery cannot follow a newer confirmation. The worker's persisted five-second confirmation/recovery policy supplies the
transitions; chart shading or a single model label does not directly send alerts.

Keep the selected run's tab open. Browser/OS permission, background timer
throttling, suspension and connectivity affect delivery. There is no closed-tab
push, email/webhook dispatch, multi-user routing or automated remediation in
this version. Model accuracy and training root cause remain experimental.

The core acceptance test reads a pinned 240-observation slice of actual job
90538, imports it through the public contract/API, and runs the saved model and
incident processor without overriding classifications. It obtains 47 contention,
133 healthy and 60 warmup outputs, a confirmed then recovered incident, and stable
identity after retry. Browser tests separately substitute the native Notification
API to verify opt-in, confirmation/recovery, duplicate/reload suppression,
replay/stale/future safeguards, permission denial, filters and connection errors.
Actual OS notification display is a user permission check, not an automated
provider-delivery assertion. Production-container and real-recording visual
checks are recorded in [the current handoff](project-info.md).

## API and calculation semantics

The Completed training steps panel uses an independent, deduplicated event stream. Its chart shares the capture's UTC time domain and zoom scope with GPU/port charts. It shows per-bucket mean duration, distinct recorded/eligible counts, warmup/clock exclusions, pooled steady P95, per-rank P95 and processing rates within measured steps. Missing declared ranks are described as having no completions in the window; they are not classified as stalled. Node filtering and evidence export include progress, even for a capture with no GPU samples yet. Progress coverage is a count of unique events, never divided by poller sample count.

Use a new recording with the opt-in recorder; old captures cannot acquire individual steps from lifetime-average logs. Timing methods remain visible, including the synchronized GPU wall-clock method and CPU-only method used in controlled tests. Per-rank rates exclude gaps outside the measured intervals and cannot be summed into global job throughput. Comparing durations establishes neither slowdown relative to a baseline nor a network cause; collective/input phase instrumentation and validated baselines remain future work.

`GET /api/v1/runs/{run_id}/investigation` uses the existing cluster-scoped reader authorization. It requires finite epoch `start`/`end` bounds spanning 1 ms to 24 hours, and accepts `node_id`, `gpu_index` and `bins` (10–240). Output is capped to 2,000 source/bucket points, with buckets no smaller than one second. Source summaries use the full indexed window, not chart downsampling. All queries share the run's last committed ingestion-order snapshot.

GPU mean and low/busy fractions are weighted by valid observations, not elapsed time. Low activity is `<10%`; busy observations are `≥80%`. Aligned peer comparison requires at least two eligible readings from every selected expected GPU in a bucket. The inspection threshold is a spread of at least 25 percentage points while one peer is at least 50% active. A spread is not proof of a slow rank. Busy-interval evidence requires at least three consecutive eligible buckets, all selected GPUs at `≥80%`, and does not bridge missing buckets.

Packet and wait rates are native counter deltas divided by each observation's actual positive polling interval; summaries average those observed rates. Wait remains ticks/second, not time percentage. Invalid or quality-flagged values are excluded independently. Step analysis additionally requires a causal observation timestamp and excludes legacy unknown-alignment values. A repeated completed-step reading is still an observation, not an additional distinct step.

The current method is `observation-v1`, an explicit set of inspection rules. It does not estimate MFU, billing savings, whole-cluster utilization, lost GPU hours, network root causes or production incident state. Memory used and v2 capacity are displayed in GiB. Peak memory percentage uses matched reliable used/capacity observations, with its own coverage count; it is not compute efficiency or evidence that a job can safely use a smaller GPU. No extra model inference runs inside requests.

## Verification

```bash
cd console
npm run typecheck
npm run format:check
npm run build
npx playwright install chromium
npm run test:e2e
```

The browser suite uses controlled test fixtures and checks recorded-window defaults, evidence review, keyboard dismissal, source filtering, coverage, exports, list search, error/empty states and phone layout. It does not require private HPC access. For a preinstalled compatible Chromium browser, set `PLAYWRIGHT_EXECUTABLE_PATH` when running the tests.

The Python investigation tests use disposable PostgreSQL to check scoped authorization, full-window calculations, quality exclusion, rate normalization, eligible peer comparisons and missing-data behavior. Existing frozen-model manifest failure from the merged upstream artifact remains visible; this console does not change or promote that artifact.

Verification on November 30, 2026: the production console image built successfully; TypeScript, Prettier and Python Ruff checks passed; all six browser acceptance tests passed against the production container. The complete Python suite against disposable PostgreSQL reported 117 passed and one failure: `test_model_bundle_matches_the_recorded_baseline`, because upstream changed the model artifact without updating its frozen manifest. The four new investigation tests passed. An isolated browser also inspected the real two-node, 556-sample HPC capture on desktop and phone; opening and applying its time window preserves fractional timestamps. Screenshots are local ignored artifacts under `spool/console-review/`.

After adding v2 device context, the complete PostgreSQL suite reports **132 passed and the same one upstream model-manifest failure**; all **eight browser tests** pass. API/console production images, TypeScript, Ruff and Prettier pass. Tests cover immutable metadata conflicts, unchanged v1 hashing, invalid/flagged capacity exclusion, per-sample ratios, device changes, historical unknowns, and restoring indexed context from raw batches after downgrade/upgrade.

The local run `hpc-demo-176952-capacity-replay` reprocesses the saved real CSVs in replay mode: 556 samples, 278 per GPU, each with 12 GiB reported capacity and 16.6% peak matched memory use. Model/UUID remain unknown because those columns were absent in the original recording. The original `hpc-demo-176952` remains unchanged at 556 samples. Desktop/phone inventory screenshots are in the ignored review directory. No new HPC allocation was needed; the newly updated poller has parser coverage, but device identity still needs a fresh hardware run after uploading the new sources.

The completed-step slice was verified with fresh Slurm job `177015`: **558 GPU/poller samples and 1,852 unique completed-step events**, 926 per rank on `g2.hpc.coe` and `g4.hpc.coe`. Ten warmup steps were excluded, leaving 1,842 eligible steps, no local clock-discontinuity flags, and pooled steady P95 of 92.1 ms. Per-rank measured-step rates were approximately 174.2 local examples/second; these are not end-to-end job throughput. Exact event-ID set hashes match the retained raw JSONL files. The fresh poller also recorded both P100 model names and one device UUID per source. The Slurm allocation completed in 2 minutes 21 seconds and was released.

Verification after this slice: **148 Python tests pass** against disposable PostgreSQL, with the same upstream model-manifest failure; **nine browser tests pass**, including progress-only captures with node filtering. Production builds, TypeScript, Python formatting/lint and frontend formatting pass. The new migration is `0004_training_progress`. Raw run artifacts and reconciliation are retained under ignored `spool/hpc-demo-177015/`.

The next checkpoint adds the **ML classifications** panel, backed by the separate durable inference worker. It shows whole-window class counts, withheld/warmup counts, run queue status and the newest 20 processed samples with probabilities, original measurement time, processing time and step provenance. The panel polls while work remains and follows explicit refresh, node and time filters. These classifications are not confirmed incidents; the experimental model stage and disabled alerts/actions are visible. The reader credential remains server-side.

The saved model processed all 1,440 samples of `label2_extensive_90538`: 826 healthy and 480 contention classifications, with 120 warmup and 14 unavailable measurements. It also produced 222 eligible healthy classifications for `hpc-demo-177015`; other samples were warming up or lacked eligible step context. Older captures without step measurements remain unavailable rather than being reported healthy. Exact persisted predictions survive worker/API recreation without duplicate or changed outputs. This uses existing recorded captures, not a new live HPC allocation or independent accuracy experiment.

Current validation: **161 Python tests pass**, including the active serving-bundle integrity check and unchanged golden fixture expectations; **10 browser tests pass** (run sequentially with the installed Brave executable). Production API, worker and console images, TypeScript, Ruff and Prettier checks pass. The prior frozen-manifest failure above records historical checkpoints: the original manifest is retained unchanged, while the qualified retrained artifact now has its own serving manifest and integrity gate. Desktop/phone ML screenshots and result summaries are retained under ignored `spool/inference-review/`.

The next review slice adds **Model health & detections** above the GPU charts. Per-node/GPU state tracks retain warming-up, unavailable and absent-prediction buckets; mixed cells prioritize abnormal states and expose exact observation counts in their accessible labels/tooltips. These colors indicate observations in a bucket, not a continuous duration. A prominent summary separates abnormal observation counts from sustained source detections. Clicking a cell or detection applies the same node/time scope to model evidence, telemetry and completed-step charts. Red/amber chart bands mark sustained contention/pause evidence across selected sources, with the latest 100 detections shown when capped.

`GET /api/v1/runs/{run_id}/health?start=...&end=...` uses existing reader authorization and cluster isolation, a maximum 24-hour window, optional node/GPU filters, and one repeatable-read snapshot. SQL computes contiguous segments within each model/source/collector session; ≥5 seconds and at least three abnormal observations qualify. Gaps over 1.5 seconds, duplicate timestamps, unknown outputs, state changes and collector restarts break continuity. Recovery requires the immediately following healthy segment to last ≥5 seconds without a preceding gap. Recent terminal abnormal evidence expires to “Recovery not observed” after ten seconds without new evidence, never to healthy. These conservative thresholds are an experimental display policy, not calibrated alert performance.

The timeline contains at most 2,000 source/time cells (120 per source maximum) and the latest 100 detections with an exact total and truncation flag. Select a node for allocations exceeding 2,000 sources. Detection durations are first-to-last observed times **within the selected window**, so narrowing the window can shorten/remove a detection. Historical recordings are labeled as recorded evidence, never current alerts. Current detections are read-time projections, not durable incident records; acknowledgement, notification delivery, incident persistence and remediation remain subsequent work. The model-serving manifest reports server delivery disabled; the later open-console alert feature below is based on persisted incidents.

Validation for this slice: **164 Python tests and 12 browser tests pass**; production API/console builds, Ruff, TypeScript and Prettier pass. The real Label 2 recording retains 480 contention and 826 healthy classifications. It produces two sustained source detections: `g2` and `g7`, each 240 abnormal classifications over 119.5 seconds, both followed by observed recovery. The browser verified chart bands, source/window navigation and phone layout without horizontal page overflow or JavaScript errors. Review screenshots are ignored local artifacts under `spool/health-review/`. No new HPC job or stress workload was launched.

The durable incident slice adds **Incident history** below the first telemetry/evidence charts. Stable records show suspected, confirmed, recovered, stale and dismissed states, supporting model/policy versions, source IDs, original evidence times, observation counts and acknowledgement. Opening transition history shows ordered persisted events, distinct measurement/recording timestamps and saved five/ten-minute model context with partial-history and withheld-input counts. This complements the window-scoped health projection; zooming no longer changes an incident's identity or its stored confirmation context. Unresolved incidents remain discoverable when the chart window moves beyond their last evidence; closed incidents follow the selected window. Selecting measurements scopes the charts to that incident's source and evidence interval.

Acknowledgement uses the optional [operator capability](ingestion.md#durable-incidents-and-local-acknowledgement), stays separate from recovery, and survives refresh/restart. Missing operator configuration leaves reads working with the action disabled. Same-origin checks and a fixed POST allowlist protect the local BFF; API reader/publisher roles cannot acknowledge. The React panel polls the durable incident inbox every five seconds and displays incomplete-processing/error states explicitly. It does not send external notifications or represent a production-qualified alert policy.

Verification: **170 Python tests and 14 isolated browser tests pass**, including transactional crash rollback, restart/checkpoint behavior, concurrent processing, role/cluster isolation, idempotent acknowledgement, gap/session/late-data boundaries, delayed recovery, ordered events, migration rollback/rebuild, partial model context and browser write protections. API, inference-worker and console images build; TypeScript, Ruff and formatting pass. The real recording has two recovered incidents and six audit transitions, with all 3,111 existing prediction/eligibility records retained. Screenshots are private ignored artifacts in `spool/incident-review/`; no historical incident was acknowledged just to exercise the UI.

December 1 core-delivery follow-up: 211 PostgreSQL-suite tests pass, including the real-model ingestion-to-recovered-incident proof. The new top-level banner and opt-in browser notifications complement the existing inbox; TypeScript, formatting and the production build pass. All 21 browser cases pass against the production container, including the original 14 and seven alert delivery/suppression cases. Prior paragraphs are historical checkpoints; see the current handoff for final counts and live trial status.
