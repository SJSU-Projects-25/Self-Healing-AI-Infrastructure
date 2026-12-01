# Stored telemetry and Streamlit monitoring

The monitoring workspace reads PostgreSQL telemetry through the authenticated API. It lists runs, filters by time/node/GPU, charts GPU utilization and memory, InfiniBand transmit wait/data, and training step observations, and separates measurement freshness from batch receipt time. The original CSV explorer remains available under **Recorded experiments**.

This slice displays raw telemetry. Inference, incident state, publisher backlog, job lifecycle/end detection, and automated remediation are not implemented here. A replay badge always identifies historical data. A fresh data badge is not a healthy model prediction.

## Start the dashboard

First follow [local ingestion](ingestion.md) to initialize private database files, start the API, and create a publisher. If upgrading an existing installation, follow the migration instructions below before restarting it.

Provision a separate reader for the same cluster as the uploaded run:

```bash
export LOCAL_UID="$(id -u)"
export LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion run --rm --no-deps \
  --volume "$PWD/secrets:/output" \
  api lens-admin create-reader \
  --name "local dashboard" --cluster-id sjsu \
  --token-file /output/reader_token
docker compose -p lens-local-ingestion --profile dashboard up --build -d --wait dashboard
```

Open <http://127.0.0.1:8501>. The API and dashboard bind to loopback; PostgreSQL has no host port. The optional `dashboard` profile requires the reader file. Publisher tokens cannot read telemetry, and reader tokens cannot post batches. Tokens are cluster-scoped, hashed in storage, and revocable with `lens-admin revoke-credential --credential-id ID`. Credential provisioning refuses to overwrite an existing file. Reader credentials stay in the Streamlit server process and never become browser configuration.

The dashboard container has no database credentials or model artifact. Its read-only `./data` mount supplies the original recorded explorer. Set `LENS_DASHBOARD_PORT` to change the host port. The image uses the locked dashboard extra, runs without root, and disables usage statistics. The Arrow compatibility bound preserves the existing NumPy 1.26 model environment when all extras are installed together.

For native development, use `make sync`, then:

```bash
uv run --locked --extra inference --extra api --extra dashboard \
  streamlit run dashboard_app.py --server.address 127.0.0.1
```

The server defaults to `LENS_API_URL=http://127.0.0.1:8000` and `LENS_READER_TOKEN_FILE=secrets/reader_token`; override these environment variables for another local API/credential. This local dashboard has no end-user sign-in; cloud exposure requires the separately planned authentication/TLS deployment work.

## Upgrade an existing local stack

The current head is `0006_incident_lifecycle`, which adds durable incidents, ordered audit history and operator credentials after the inference, device-context and completed-step migrations. Stop both inference and incident workers during migration; see the [incident setup and rollback notes](ingestion.md#durable-incidents-and-local-acknowledgement). Follow the same backup/build/migrate/restart sequence below before enabling updated services. The [contract guide](contracts.md) describes data compatibility; [inference setup](ingestion.md#asynchronous-saved-model-inference) covers worker startup and rollback. Device context, completed steps and saved-model results appear in the React console; Streamlit continues using its v1-compatible poller measurement projection.

Migration `0002_telemetry_queries` creates the indexed sample projection and backfills all existing batch payloads. It also caches per-run/source counts and measurement timestamps. Stop ingestion for the migration: an older API version cannot maintain the new projection. Keep the existing secrets and volume.

```bash
docker compose -p lens-local-ingestion build api
docker compose -p lens-local-ingestion --profile dashboard stop dashboard api
```

Take a private database backup before applying the migration:

```bash
umask 077
docker compose -p lens-local-ingestion exec -T postgres \
  pg_dump -U lens -d lens > /private/tmp/lens-before-query-migration.sql
docker compose -p lens-local-ingestion run --rm --no-deps migrate
docker compose -p lens-local-ingestion up -d --wait api
```

The migration rejects conflicting historical sample identities or collector observations instead of dropping them. On failure, PostgreSQL rolls back the migration; reconcile the raw batches before retrying. This offline backfill is intended for the prototype dataset and inherits the current database statement timeout. A large archive needs a separately reviewed batched migration with a maintenance timeout. Do not run `down --volumes` against the application stack.

Create the reader as above, then start the dashboard. When downgrading to the older schema, reader credentials are revoked before their role column is removed; they cannot silently become publishers. Stop the newer API before downgrade and use its matching older version afterward.

## Read API

Every route uses `Authorization: Bearer <reader-token>` and derives the cluster from that credential. Cross-cluster run names return 404. Invalid/revoked/wrong-role credentials return 401. Database failures return retryable 503 responses. Interactive schemas are available at <http://127.0.0.1:8000/docs>.

| Route | Parameters | Result |
| --- | --- | --- |
| `GET /api/v1/runs` | `limit` 1–100 (default 50), optional `cursor` | Newest received runs first, source progress, next cursor, server time |
| `GET /api/v1/runs/{run_id}` | Run identifier | Counts, original measurement range, source freshness, receipt time |
| `GET /api/v1/runs/{run_id}/telemetry` | Required `start`, `end`; optional `node_id`, `gpu_index`, `limit` 1–2,000, `cursor` | Ordered original samples, fixed ingestion snapshot, next cursor |
| `GET /api/v1/runs/{run_id}/series` | Required `start`, `end`; optional `node_id`, `gpu_index`, `max_points` 20–2,000 (default 600) | Bucket mean/min/max/count by source, full-window statistics |

Times are finite UTC epoch seconds, with a half-open `[start,end)` window between one millisecond and 24 hours. GPU `-1` explicitly selects legacy unknown identity. IDs are bounded to the telemetry contract. Cursors are opaque, query-bound continuation positions; do not modify them or reuse them with changed filters. They are not authorization credentials. The sample page default is 500.

Sample pagination uses `(timestamp,sample_id)` plus the run's last committed ingestion order. A new or late-arriving sample cannot shift an in-progress page sequence; restart without a cursor to see new arrivals. Per-run ingestion serialization makes this order a committed prefix. The run list uses `(created_at,id)` keyset pagination: newly created runs appear on the first page when refreshed. Changing page size is allowed; offset pagination is not used.

The chart response shares a fixed ingestion snapshot across its aggregation/statistics queries. The total returned source/bucket points cannot exceed `max_points`. Select fewer sources if that budget is smaller than the source count. Buckets return original extrema alongside means, and counts reflect all observations. Null/flagged metric values are excluded independently per metric, except replay step values flagged `legacy_alignment_unknown`, which remain visible with a warning. P95 step duration is weighted by telemetry observations, including repeated readings of a completed step; it is not a distinct-step latency distribution. InfiniBand fields retain counter deltas per poll; charts do not claim byte/second conversion or sum counters repeated across GPUs.

Run/source freshness uses original measurement time: live measurements older than 15 seconds are stale, missing expected sources remain explicit, and timestamps over five seconds ahead report clock skew. Recorded runs keep their historical identity even when uploaded now. A stale live chart uses server time for its latest window, so a stopped producer does not look current. Auto refresh is opt-in and polls every five seconds; historical windows stay fixed. No completed-job status is inferred from silence.

## Storage and verification

Raw batches remain immutable. Sample indexing, deduplication, source progress, and pending inference state are committed in the same transaction before acknowledgement. An identical sample repeated in a different batch is stored once; changed content under the same sample ID, or a different ID for an existing collector observation/sequence, rejects the whole new batch with 409. Runs are bounded to 256 sources. The indexes cover run/time and run/node/GPU/time. Retention/rollups and physical partitioning remain later operational work; bounded chart output does not make an unbounded raw archive free.

`make check` includes Streamlit AppTest checks for rendering, source selection, replay/stale/empty/API-error states, chart ranges, and credential redaction. `make integration` additionally tests PostgreSQL migration/backfill, role and cluster boundaries, cross-batch sample conflicts, snapshot pagination with late arrivals, aggregation extrema, quality exclusion, and full-window statistics. Its temporary database is separate from the persistent local application volume.
