# Local PostgreSQL ingestion

The API accepts authenticated `telemetry-v1` and `telemetry-v2` batches and stores the complete payload, semantic hash, original receipt time, publisher identity, and pending-processing state in PostgreSQL. It also indexes distinct samples in the same transaction for [bounded queries and Streamlit monitoring](monitoring.md). It performs no model inference or notifications. Upgrading an existing stack requires stopping ingestion during the sample backfill; follow the migration instructions in that guide first.

## Start the local stack

From the repository root, with Docker running:

```bash
uv sync --locked --extra inference --extra api
uv run --locked --extra api lens-admin init-local-secrets
export LOCAL_UID="$(id -u)"
export LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion up --build -d --wait api
```

The secret initializer creates `secrets/postgres_password` and `secrets/database_url` as private files and refuses to overwrite existing files. The directory is excluded from Git and container build contexts. Keep these files while reusing the database volume; generating another password does not change a password already stored in PostgreSQL.

Compose runs PostgreSQL, a one-shot Alembic migration, and then the API. The application database has a persistent named volume. PostgreSQL has no published host port; the API is exposed only at `http://127.0.0.1:8000`. Set `LENS_API_PORT` before startup to use another localhost port. Interactive API documentation is at `/docs`.

The host UID/GID settings allow non-root API/migration processes to read host-owned `0600` secret files on bind mounts. They do not grant root access. Compose file-backed secrets are mounts, not an encrypted vault. These are local development credentials; use reviewed database privileges, TLS, networking, and backup configuration before a cloud deployment.

```bash
curl --fail http://127.0.0.1:8000/health/live
curl --fail http://127.0.0.1:8000/health/ready
```

Liveness does not depend on PostgreSQL. Readiness checks database access and the expected migration revision. A reachable but outdated schema is not ready. Stopping the database returns retryable failures rather than successful delivery receipts.

## Create a publisher credential

Create a credential for the `sjsu` cluster used in the example payload:

```bash
docker compose -p lens-local-ingestion run --rm --no-deps \
  --volume "$PWD/secrets:/output" \
  api lens-admin create-publisher \
  --name "local publisher" \
  --cluster-id sjsu \
  --token-file /output/publisher_token
```

The command writes a randomly generated token to a private file and prints only its credential ID and file path. PostgreSQL stores a SHA-256 token hash, not the token. Record the returned credential ID for revocation. One token authorizes ingestion into exactly one cluster and does not grant a query/admin API role. Existing token files are never replaced.

## Send an example batch

This example reads the token file without placing it in command-line arguments or printing it:

```bash
uv run --locked --extra api python - <<'PY'
import json
import urllib.error
import urllib.request
from pathlib import Path

payload = json.loads(Path("tests/fixtures/telemetry-v1.json").read_text())
payload["mode"] = "replay"
payload["run_id"] = "local-api-example"
token = Path("secrets/publisher_token").read_text().strip()
request = urllib.request.Request(
    "http://127.0.0.1:8000/api/v1/batches",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    method="POST",
)
try:
    with urllib.request.urlopen(request, timeout=10) as response:
        print(response.status, response.read().decode())
except urllib.error.HTTPError as error:
    print(error.code, error.read().decode())
    raise SystemExit(1)
PY
```

The first submission returns `202` and an accepted receipt. Repeating it returns `200`, duplicate status, and the original receipt time. Changing a measurement under the same identity returns `409`; it does not replace the stored payload. The example uses replay mode so later processing can distinguish it from live evidence.

## Response and transaction behavior

| Status | Meaning and caller action |
| --- | --- |
| `202` | New batch committed with pending status; verify receipt identity/hash and acknowledge locally |
| `200` | Identical batch already committed; verify the original receipt and acknowledge locally |
| `401` | Missing, invalid, or revoked token; correct credentials before retrying |
| `403` | Valid token belongs to a different cluster |
| `409` | Batch content conflicts, or the run ID already belongs to another job/mode; investigate identity |
| `413` | Body exceeds 1 MiB; split the producer batch |
| `415` | Unsupported content type or compression; send uncompressed application/json |
| `422` | Malformed/ambiguous JSON or contract validation failure; correct the payload |
| `408` | Reading the body exceeded the ten-second allowance; delivery can be retried |
| `503` | Database/pool/schema unavailable; keep the batch and retry with backoff |

The route checks actual streamed byte count, not just Content-Length, rejects duplicate JSON keys/non-finite numbers, and then uses normal contract validation. Validation responses omit submitted values. Errors and logs do not include bearer tokens or database connection strings.

One database transaction inserts or finds the run, locks its metadata, checks immutable job/mode identity, and inserts the batch with `processing_status=pending`. A uniqueness constraint covers run, producer, producer session, and sequence. Concurrent retries serialize within a run and return one accepted receipt plus duplicate receipts. A raised conflict rolls back the transaction. A failed commit cannot return `persisted=true`. If a response is lost after commit, retrying returns the stored receipt.

Raw measurements currently live inside the JSONB batch. Sample normalization, per-sample cross-batch uniqueness, inference leases/checkpoints, retention jobs, and query endpoints are not implemented in this package. Identical batch retries cannot create extra pending work. PostgreSQL persistence protects acknowledged batches against ordinary application/container restarts; full disk/host-loss recovery still needs the planned off-host backups.

## Revoke and rotate

```bash
docker compose -p lens-local-ingestion run --rm --no-deps \
  api lens-admin revoke-publisher --credential-id YOUR_CREDENTIAL_UUID
```

Revocation preserves existing receipt/audit rows and rejects subsequent requests with that token. To rotate, create a new credential into a different token file, update the publisher, and revoke the old ID. No public endpoint creates credentials.

## Migrations and native execution

The first migration creates `publisher_credentials`, `runs`, and `batches`, with constraints, foreign keys, and a pending-work index. The API never runs `create_all` or upgrades its schema on startup. Run migrations explicitly before a release.

Native commands read exactly one of `LENS_DATABASE_URL` or `LENS_DATABASE_URL_FILE`. The URL must use `postgresql+psycopg` with an explicit host and database. Prefer the file option for real credentials. The Compose-generated URL uses the internal hostname `postgres` and is intended for container execution.

```bash
uv run --locked --extra api alembic upgrade head
uv run --locked --extra api uvicorn lens.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

For schema changes, create a reviewed Alembic revision, test upgrade/downgrade against a disposable database, and run Alembic's schema comparison. Downgrading the initial migration deletes the ingestion tables; it is a test/recovery operation requiring an appropriate backup and explicit authorization on real data.

## Verification and lifecycle

`make check` runs local contract, API validation, credential-file, and model regression checks. PostgreSQL integration tests are explicitly skipped without `LENS_TEST_DATABASE_URL`. `make integration` starts a separate temporary PostgreSQL instance and runs all tests, including real migrations, concurrent delivery, conflicts, scopes/revocation, rollback on commit failure, API recreation, and database constraints. It never uses the application volume.

```bash
make integration
docker compose -p lens-ingestion-test -f compose.test.yaml down
```

Stop the local application when finished:

```bash
docker compose -p lens-local-ingestion down
```

The named application volume remains for the next startup. Do not remove it or the secret files as routine container cleanup. Cloud deployment, HTTPS, off-host backups, publisher retrying, and public exposure are separate implementation/review steps.

## Asynchronous saved-model inference

The optional `worker` profile consumes the existing PostgreSQL batch inbox outside HTTP requests. The API still acknowledges only committed ingestion; expensive feature/model work happens separately. This is a durable database work queue, not a separate broker shielding PostgreSQL from ingestion writes. Request limits, storage retention and sustained-load measurement remain necessary.

For an existing local stack, retain its secrets and volume, take a private backup, build the new images, apply migration `0005_inference_worker`, then start the services:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
umask 077
docker compose -p lens-local-ingestion exec -T postgres \
  pg_dump -U lens -d lens > /private/tmp/lens-before-inference.sql
docker compose -p lens-local-ingestion build api worker console
docker compose -p lens-local-ingestion run --rm --no-deps migrate
docker compose -p lens-local-ingestion --profile worker --profile console \
  up -d --no-deps --wait api worker console
docker compose -p lens-local-ingestion logs --tail 30 worker
```

The worker runs without root, publishes no port, uses the database secret at runtime, caps the container at one CPU/768 MiB, and restricts model/library threads. These are configured limits, not a measured throughput guarantee. It loads the trusted model once per process. For native development with the existing private database configuration: `uv run --locked --extra api --extra inference python -m lens.worker`. `--once` drains currently eligible work and exits; fresh batches have a three-second settling grace, and delayed retries may require another invocation.

Workers lease a whole run for 60 seconds and claim its oldest unfinished batch. Each source group renews the lease. Another worker can process a different run, but cannot commit results using an expired/replaced token. Predictions and completion commit in one transaction; `(run, sample, model version)` deduplicates repeated samples. Errors retry with a bounded delay and a three-attempt computation budget, then remain visible as failed work. Logs omit raw payloads and database exception parameters. Training-progress envelopes are dispatched as already-indexed context, not passed to the telemetry classifier.

The new serving manifest pins the current retrained artifact, feature schema, threshold, legacy feature code and runtime separately from the unchanged historical baseline. It verifies 53 feature names and three classes, and the compatibility test reproduces 120 healthy/40 contention fixture predictions. The active integrity gate now checks this verified serving version rather than expecting the retrained file to match the historical revision's hash. The historical manifest and golden fixture expectations remain unchanged. The bundle is **experimental**: runtime/fixture compatibility is not independent validation of live step adaptation or alert reliability.

The worker requires valid GPU/IB measurements, actual polling interval, one GPU per node, and 30 seconds of contiguous eligible history. Gaps, changed source sequences and missing critical inputs restart warmup instead of being imputed into a healthy state. With exactly one declared training rank on that node, it can join only a completed eligible step at or before the sample, within 1.5 seconds. CUDA-local indices are not used as physical device mappings. Legacy unknown-alignment step values are permitted only as explicitly labeled replay proxies. Both adaptations remain experimental. Historical samples arriving behind a processed stream checkpoint receive `late_data` with no class; automatic historical recomputation and model-version reprocessing are separate work.

`GET /api/v1/runs/{run_id}/predictions` uses the existing cluster-scoped reader permission. It accepts bounded `start`/`end`, node/GPU filters, `model_version`, `limit` (1–2,000), and a query-bound cursor. It returns model provenance, actual class probabilities, eligibility reasons, whole-window counts and run-wide queue status. Descending measurement-time pagination fixes a prediction-ingestion snapshot; new writes do not enter an existing page sequence. The console shows the newest 20 results and refreshes while work remains; explicit telemetry refresh also refreshes ML results. Current evidence export retains its existing telemetry/training snapshot; predictions can be read separately through this endpoint.

Stop the worker before downgrading schema. Downgrading revision 0005 removes derived predictions/model registration and requeues worker-owned batches. After re-upgrading and restarting the worker, raw batches regenerate those results; original measurement/batch identities and hashes remain unchanged. Never use schema downgrade as a routine reprocessing command. Alerts, incident confirmation/recovery, demo controls, continuous cluster-wide deployment and bounded local retention are not implemented by this inference slice.

### Window-scoped health evidence

The protected `GET /api/v1/runs/{run_id}/health` endpoint projects saved predictions into bounded source timelines and sustained detections. It accepts `start`, `end`, optional `node_id` and `gpu_index`, selects the current registered model, and returns its version and prediction snapshot. It does not change predictions or insert incidents. Five seconds of contiguous abnormal outputs qualifies a detection; five subsequent contiguous healthy seconds establishes observed recovery. Missing outputs, time gaps and collector session boundaries interrupt evidence. UI policy `sustained-v1` is experimental and notifications remain disabled. See [the console behavior and limitations](console.md) before treating counts as incidents or live alerts.

## Durable incidents and local acknowledgement

Migration **`0006_incident_lifecycle`** adds incident cursors, per-source stream state, stable incident records and ordered audit events. The separate `incidents` service runs `python -m lens.incident_worker` using the API image (no model load), with a 192MiB/0.5CPU configured container limit. The `worker` profile enables both inference and incident processing; when specifying service names, include `incidents` explicitly. New and already-stored predictions are consumed in bounded 500-record transactions. A locked run/model/policy cursor, stream updates, incident changes and events commit together. Rolled-back work is retried; committed checkpoints and deterministic identities prevent duplicate confirmations after restart. Discovery/backfill runs automatically; prediction records are not rewritten.

Policy `incident-v1` is experimental. The first abnormal output creates a suspicion. Five seconds and at least three contiguous same-state abnormal outputs confirm it; at least five contiguous healthy seconds confirm recovery. Short healthy interruptions of a confirmed fault stay within its incident. Gaps over 1.5s, unknown outputs and collector changes interrupt evidence; they cannot recover a fault. Silence marks confirmed evidence stale after ten seconds, and dismisses unconfirmed suspicion. Delayed but measurement-contiguous evidence can subsequently recover a stale incident; a measurement gap starts independent evidence. Late/out-of-order predictions never rewrite prior lifecycle transitions. Stale sweeping waits until the run/model cursor has no committed prediction backlog. Five/ten-minute model context at confirmation and recovery is stored with its input snapshot, counts and observed span; partial history and unknown inputs remain explicit.

Read endpoints use the existing reader credential:

- `GET /api/v1/runs/{run_id}/incidents?start=...&end=...` accepts node/GPU filters and `limit` 1–100 (default 50), returns counts, truncation and pending prediction count. A ≤24-hour window applies to recovered/dismissed incidents; unresolved suspected/confirmed/stale incidents remain visible even when their last evidence predates the window. A future incident whose first observation follows the window is excluded.
- `GET /api/v1/runs/{run_id}/incidents/{id}` returns persisted evidence plus the latest 100 ordered audit events and exact total/truncation metadata.
- `POST /api/v1/runs/{run_id}/incidents/{id}/acknowledge` requires a separate **operate** credential. Acknowledgement is idempotent, records the credential ID/time and one audit event, and does not change health status. Operator tokens cannot ingest or read; publisher/reader tokens cannot acknowledge.

Provision the optional local operator capability after migration, keeping existing secrets:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion run --rm --no-deps \
  --volume "$PWD/secrets:/output" api lens-admin create-operator \
  --name "local incident review" --cluster-id sjsu --token-file /output/operator_token
docker compose -p lens-local-ingestion --profile worker --profile console \
  -f compose.yaml -f compose.operator.yaml up --build -d --wait api worker incidents console
```

Skip credential creation when it already exists. Without the optional override, incident reads work and acknowledgement is disabled in the UI. The override mounts the operator token only in the console server; neither token reaches the browser. The BFF permits only the fixed acknowledgement route and requires the same local origin, rejecting cross-origin requests and arbitrary writes. This is a local service credential, not individual end-user authentication. The database persists the credential ID responsible for review. Use the same cluster ID as the reader and uploaded runs. Compose/operator files do not expose another network port.

For an existing stack, take a private `pg_dump`, stop API, inference and incident workers, build the updated images, explicitly run migration, then restart the selected services; include `compose.demo.yaml` if retaining the tunnel. Downgrading 0006 deletes derived incidents/audit history/checkpoints while preserving raw batches, steps and predictions. Operator credentials are revoked before their role is normalized for older software. Re-upgrading and processing rebuilds incidents but **cannot restore acknowledgements or original audit history**; restore the backup to preserve those. Never downgrade an application database as routine cleanup.

The durable incident/event tables are the in-app alert inbox. They do not send email, Slack, webhooks or OS notifications, and do not trigger remediation. Run mode keeps replay and live evidence separate; the frontend labels old captures historical. No change to the model artifact or its experimental qualification is implied. Incident history/state retention, alert-performance validation, end-user identity and controlled demo mode remain follow-up work.
