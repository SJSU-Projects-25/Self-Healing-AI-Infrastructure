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
