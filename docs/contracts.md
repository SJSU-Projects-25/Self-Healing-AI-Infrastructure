# Telemetry ingestion contract

`telemetry-v1` is the versioned producer-to-server data format. The ingestion API validates batches, commits them to PostgreSQL as pending work, and then issues matching durable receipts. The executable types are in `lens/contracts/telemetry.py`, with a generated [JSON Schema](schemas/telemetry-v1.schema.json), a [complete example](../tests/fixtures/telemetry-v1.json), and [API setup instructions](ingestion.md).

The same endpoint also accepts `telemetry-v2`, which adds observed GPU identity and capacity. Its [JSON Schema](schemas/telemetry-v2.schema.json) and [example](../tests/fixtures/telemetry-v2.json) are separate; v1 parsing, normalized payloads and semantic hashes remain unchanged. Deploy the new API and database migration before enabling v2 publishers. An old API rejects v2 explicitly.

## GPU context in v2

Each v2 sample requires a nullable `gpu_context`. A present context contains nullable `uuid`, `model`, `memory_total_mib`, and `memory_quality`. Model and UUID are bounded display strings, not a guarantee of scheduler ownership or globally unique placement. An unknown GPU index cannot carry device context. Memory capacity is positive MiB, matching the poller's `nvidia-smi` memory values despite the older CSV header's `_mb` suffix. A missing capacity requires `not_collected` or `read_error`; a present flagged capacity is excluded from calculations. Reliable used memory cannot exceed reliable capacity.

Context is captured beside each sample, participates in its batch hash, and is indexed atomically with the raw payload and receipt. Changed context under an existing sample identity is a conflict, not a metadata update. Migration `0003_gpu_context` adds a nullable JSONB column, leaving historical v1 samples unknown. Downgrading removes only that projection; re-upgrading restores v2 context from each sample's original raw batch. Rollback to a v1-only API requires stopping v2 producers first.

The investigation response reports distinct models/UUIDs, observed capacity range, eligible counts and peak matched memory percentage per node/GPU in the selected window and ingestion snapshot. Percentages are computed for each reliable used/capacity pair before taking the maximum; dividing unrelated peaks would be incorrect. Device/capacity changes remain visible instead of collapsing the window into one current hardware label. The paginated `/telemetry` endpoint retains its v1-compatible measurement projection; the investigation endpoint supplies device context summaries. No missing context is inferred from hostnames or current hardware inventory.

The CSV batcher opts in with `--schema-version telemetry-v2`; its default remains v1 for existing deployments. Version choice is persisted in producer state, so changing a running producer's schema requires a new state/output and deliberate run/session handling. The updated poller adds `gpu_uuid` and `gpu_model` columns to new CSVs and retains existing memory capacity. Older CSVs can supply capacity while identity stays null. Reprocessing a historical CSV must use replay mode and a separate run ID; it must not modify the original capture's immutable samples.

## Independent completed-step events

The upload endpoint also accepts [`training-progress-v1`](schemas/training-progress-v1.schema.json), with a [complete example](../tests/fixtures/training-progress-v1.json). It uses the same publisher authorization, body-size limit, batch identity and matching durable receipt. A progress envelope has its own producer/session/sequence, job/mode/window, training session ID, complete rank-to-node placement, and 1–1,000 completed-step events. Telemetry-v1/v2 payloads and hashes remain unchanged. Store progress files in a separate output directory from poller batches because both use `batch_*.json` filenames.

Each event identifies its rank, node, positive step sequence, CUDA-local device index, original start/completion timestamps, positive monotonic duration, local examples processed (`items_processed` in this version), timing method and quality. It is unique within `(run, training_session_id, rank, step_sequence)`, independently of GPU polling frequency. Changed content or another event ID for an already accepted step conflicts atomically. Retrying a batch or including an identical step in a later batch cannot inflate counts. A restart needs a new shared training session ID; placement cannot change within a session. At most 256 session/rank sources may be declared per run. Training events may arrive before poller samples and do not create GPU measurements.

Events are selected by completion time in the half-open query window and the run's committed progress snapshot. A selected step may have started before the window. Wall-time/duration disagreement over 100 ms or backward wall time requires `clock_adjusted`; steady summaries exclude those events and declared warmup steps. These checks detect local discontinuities, not constant offsets between different hosts. Cross-node alignment still requires synchronized host clocks. The API never joins a future step backward into an earlier poller feature.

`training_steps` is a separate indexed projection committed with the raw batch and receipt. Migration `0004_training_progress` creates it and run counters/declared sources; re-upgrading restores it from immutable raw progress batches. Snapshot sequence values can change after projection rebuilds; event/batch identities and hashes remain stable. Total run batch count includes all accepted envelopes, while sample count remains GPU/poller observations and progress count remains distinct step events. A future inference worker must dispatch by schema and must not pass a progress envelope to a telemetry model.

The investigation response adds distinct counts, exclusions, pooled eligible P95, per-session/rank summaries, missing declared sources and at most 2,000 bucket/rank points. Per-rank processing rate is local items divided by summed eligible step durations; it excludes gaps outside measured steps and is not global job throughput. Missing completions do not prove a stalled rank. CUDA-local ordinals are not physical `nvidia-smi` indices: node filtering applies to progress, but a physical GPU filter returns `training=null` until explicit device mapping exists. The existing per-poll step field remains a separate measurement and is never counted as completed events.

## Identity and timestamps

Batch identity consists of cluster ID, run ID, producer ID, producer session ID, and a positive batch sequence fitting a signed 64-bit integer. Job ID is metadata rather than globally unique identity. Producer restarts and collector restarts need stable persisted progress or distinct session IDs; retries must preserve identity. `mode` explicitly separates live and replay data.

Every sample carries its own ID, collector session, sequence, original UTC Unix timestamp, node, and GPU index. Sequences fit signed 64-bit storage; GPU indices fit signed 32-bit storage (`-1` means unknown in historical data). Do not round timestamps to construct identities. Different GPUs at the same timestamp remain separate samples. Repeated sample IDs, source/timestamp observations, or source collector sequences inside a batch are rejected. Database constraints also enforce cross-batch uniqueness: identical repeated samples are indexed once, while changed sample content or another ID for the same collector observation/sequence rejects the new batch atomically. A run may accumulate at most 256 sources.

Windows are half-open: `window_start <= sample.timestamp < window_end`. A final partial batch uses the same rule and sets `final=true`. Sources are explicitly listed by node/GPU. Each source has exactly one `complete`, `partial`, or `missing` status; missing sources cannot carry samples, and a complete source needs at least one sample. Completeness is a producer assertion about the window, not something the server can infer from sample count.

## Measurements and quality

The eleven existing GPU/IB/step features are explicit nullable fields. A missing metric must have a quality reason: warmup, not collected, read error, counter reset, saturation, or a historical-data limitation. A reason may also flag a present but unreliable value. Consumers must inspect quality before model imputation or incident evaluation.

GPU utilization is bounded to 0–100, memory and deltas are nonnegative, and a present polling interval is positive. GPU index `-1` means unavailable GPU identity and cannot accompany measured GPU utilization/memory. IB deltas retain existing native units; they are not renamed or converted to bytes. IB port values remain node-level observations even when repeated beside per-GPU context.

A present step duration includes `step_time_observed_at`, which must not be later than the sample timestamp. A timestamp without a step duration is invalid. Historical values whose original observation time was lost require the `legacy_alignment_unknown` quality flag and are allowed only in replay. This prevents historical nearest-neighbor joins from masquerading as causal live observations.

JSON numeric strings and boolean substitutes for numbers are rejected. Non-finite numbers, duplicate object keys, unknown fields, unsupported schemas, and non-object roots are rejected. The HTTP parsing entry point must use `parse_batch` to enforce duplicate-key and body-size checks as well as model validation. The JSON Schema describes field structure but cannot express all cross-field validation rules.

## Limits and semantic hashes

Maximum body size is 1,048,576 uncompressed UTF-8 bytes, with at most 2,000 samples and 256 expected sources. These are initial fixed contract limits; changing them requires updating validation, producer splitting, and documentation together. An oversized legacy conversion fails clearly rather than dropping samples.

The payload hash is SHA-256 over the validated, normalized JSON representation with sorted object keys and stable ordering of source/status/sample lists. Creation time is excluded because retries may recreate an otherwise identical envelope; measurement times and all other semantic fields remain included. The hash is an application-specific canonical format, not an RFC 8785 implementation or an authentication mechanism.

The server accepts repeated identity/hash pairs as duplicates and rejects changed content under an existing identity. A receipt includes the full batch identity, matching hash, `persisted=true`, accepted/duplicate status, and server receipt time. The publisher must check the match before recording acknowledgement. A validated receipt structure alone does not prove persistence; only a trusted authenticated server can issue that acknowledgement after its database transaction commits.

## Legacy replay

The adapter accepts the existing `health-v1` envelope, including optional local predictions. Local predictions are deliberately excluded from the new operational payload. Cluster and job IDs must be supplied by the operator. Missing GPU identity requires an explicit known index; it is never silently assumed to be zero.

Legacy sample IDs are deterministically derived from cluster, run, node, GPU, and the original numeric timestamp. The adapter creates a stable import session for the cluster/run, preserves legacy batch sequences, and leaves unknown collector sequences and creation times null. Run IDs must identify the same real experiment across repeated imports; reuse across unrelated experiments will produce conflicts rather than safe separation.

Legacy start/end metadata describes the minimum and maximum sample timestamps inclusively. The adapter advances the end by one representable floating-point value to preserve the last sample in a half-open window; these imported extents do not reconstruct the producer's original five-second boundaries. Node completeness is unknown, so imported sources are partial. The final flag stays false because an individual old batch does not establish experiment completion.

Missing metric values stay null with historical-quality reasons. A joined legacy step duration stays available for comparison but is flagged when its observation time is unknown. Replay must never generate live notifications. These historical limitations are explicit exceptions; new live producers must provide actual sequences, creation time, and causal step observations.
