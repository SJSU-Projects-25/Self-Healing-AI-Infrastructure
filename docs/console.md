# React investigation console

The console at <http://127.0.0.1:3000> reads the existing authenticated API and turns stored samples into a scoped investigation. It uses real captures by default, including `hpc-demo-176952`, rather than an empty wall-clock window after a job stops. The [product direction](product-direction.md) explains the audience, research and commercial release gates.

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

- Choose a job capture. Saved mode uses its observed measurement range, bounded to the most recent 24 hours for a longer recording. Follow live is an explicit five-second refresh mode using server time. Stale data never implies that a scheduler job ended.
- Compare GPU kernel activity on the same timestamps. The navigator and chart drag select an interval; filters and all statistics then use that interval. Reset view restores the full available capture window.
- Use the activity map and node table to isolate a source. Return the node selector to all nodes to compare peers in the same selected interval.
- Open an observation to inspect the actual evidence and suggested checks. Available time-based findings can zoom directly to their evidence interval. Escape closes the drawer; keyboard focus remains inside it while open.
- Inspect packet and wait rates alongside activity. One GPU channel per node represents the port, avoiding cross-GPU summation. Shared-port traffic is not exclusively attributable to this job.
- Open Instrumentation to see per-metric eligible-observation coverage and the missing context needed for capacity, training and fabric diagnosis. Missing completed-step timing is a measurement gap, not a zero-duration step.
- Its observed GPU inventory shows recorded model/UUID, capacity range and peak matched memory use. Multiple identities or capacity changes stay visible. Historical uploads without context show unknown values, independently of GPU activity coverage.
- Export evidence to download the selected run metadata, query snapshot, window, source summaries and observations as JSON. No reader/publisher credential is included.

## API and calculation semantics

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
