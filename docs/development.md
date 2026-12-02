# Local development

Read [the current project handoff](project-info.md) before continuing work. Update it after every feature, including actual checks, limitations and next steps; root `AGENTS.md` makes this part of the repository workflow.

The implementation provides a locked Python environment, the `telemetry-v1`/`telemetry-v2` contracts, a legacy batch converter, model regression checks, PostgreSQL migrations, authenticated ingestion/query APIs, and a Streamlit monitoring workspace. Model-independent batching and publishing support a [finite HPC-to-laptop demo](hpc-demo.md); the optional [saved-model worker](ingestion.md#asynchronous-saved-model-inference) now processes the durable inbox and exposes experimental classifications in the React console. Durable experimental incidents, model context and operator acknowledgement are implemented; external notification channels remain subsequent work. See [local ingestion](ingestion.md) and [monitoring setup](monitoring.md) for the runnable stack. The retrained artifact is pinned by `model/serving-manifest.json`; the original frozen manifest remains unchanged as a historical reference, and its golden fixture expectations are retained.

## Environment

Use Python 3.11 and uv. The saved model was verified with NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.7.2, and joblib 1.5.2; these versions are pinned and transitive dependencies are recorded in `uv.lock`.

From the repository root:

```bash
uv sync --locked --extra inference --extra api --extra dashboard
make check
make replay-baseline
```

`make check` lints/formats only the new package, tests, scripts, and project configuration, and runs both the new tests and existing model tests. It does not reformat the legacy source tree. The baseline command runs the original replay in temporary storage, checks all 1,440 predictions, converts its 72 output batches, and verifies repeatable import with distinct sample identities.

Database integration tests are reported as skipped unless `LENS_TEST_DATABASE_URL` points to a disposable PostgreSQL database ending in `_test`. Run `make integration` to build the test image and run the complete suite against a temporary PostgreSQL 18 container. Cleanup with `docker compose -p lens-ingestion-test -f compose.test.yaml down`. The test stack uses temporary database storage and never connects to the local application volume.

For the existing dashboard:

```bash
uv sync --locked --extra inference --extra api --extra dashboard
uv run --locked --extra inference --extra api --extra dashboard streamlit run dashboard_app.py
```

The existing `requirements.txt` remains a compatibility installation path. It points to the package extras but does not replace the transitive lock; use uv for reproducible development. Application dependency additions must update `pyproject.toml` and `uv.lock` together. The standalone standard-library HPC poller does not require installation of the new application package.

## Development container

With Docker running:

```bash
docker build -f containers/Dockerfile.dev -t lens-dev:local .
docker run --rm lens-dev:local
```

The image includes the contract/API code, small fixtures, and trusted model artifacts, and runs tests as a non-root user. Without a test database it runs the local checks and explicitly skips PostgreSQL integration tests. Raw experiment directories, `tmp/`, local environments, spool state, and secrets are excluded from its build context. Base images are pinned by digest; changing them is an explicit dependency update. The separate `containers/Dockerfile.api` installs API dependencies without the model or test dependencies.

Run the full recorded baseline with a read-only data mount:

```bash
docker run --rm \
  --mount "type=bind,source=$PWD/data,target=/app/data,readonly" \
  lens-dev:local python scripts/check_replay_baseline.py
```

Use an explicit `--platform linux/amd64` build when verifying the intended x86 deployment target. A native laptop image alone does not establish target-platform compatibility. Slurm execution stays native until site-supported GPU/NCCL/IB containers are validated.

## Legacy batch conversion

Convert Madhu's saved `health-v1` JSON files without loading the model:

```bash
uv run --locked lens-replay \
  --input /path/to/run/live \
  --output-dir /path/to/converted/run \
  --cluster-id sjsu-hpc \
  --job-id 90538 \
  --legacy-gpu-index 0
```

The GPU flag is an explicit assumption for old files that omit the index; verify that the source experiment used one GPU per node. Use a separate output directory per run. The converter preserves source files, atomically publishes completed outputs, accepts identical repeated conversions, and refuses conflicting outputs. It marks every converted batch as replay and reports JSON counts. It performs no HTTP requests, database writes, or operational predictions.

For the old full replay command, the project must be importable. The checked-in baseline script sets the necessary source path; it is the preferred regression command. See [the wire contract](contracts.md) for historical-data limitations.

## Investigation console

The independent Next.js frontend uses the existing API and database. See [console setup and verification](console.md) for native and container commands, browser acceptance tests and calculation semantics. [Product direction](product-direction.md) records the research and instrumentation priorities. Streamlit remains available for recorded-data exploration.

## Review and commits

Complete relevant checks, show the change summary and proposed message, and obtain Ashish's explicit approval before each Git commit. Keep unrelated working changes and user files intact. Architecture approval and implementation approval do not grant commit approval.
