export type SourceProgress = {
  node_id: string;
  gpu_index: number;
  sample_count: number;
  last_measurement_at: number | null;
  data_status: string;
};
export type Run = {
  collection_state?: "unknown" | "collecting" | "stopped" | "failed";
  collection_ended_at?: number | null;
  compacted_before?: number | null;
  progress_count?: number;
  training_sources?: TrainingSource[];
  cluster_id: string;
  run_id: string;
  job_id: string;
  mode: "live" | "replay";
  created_at: number;
  last_received_at: number;
  first_measurement_at: number | null;
  last_measurement_at: number | null;
  sample_count: number;
  batch_count: number;
  data_status: string;
  sources: SourceProgress[];
};
export type RunPage = {
  server_time: number;
  items: Run[];
  next_cursor: string | null;
};
export type SourceSummary = {
  node_id: string;
  gpu_index: number;
  samples: number;
  first_at: number;
  last_at: number;
  gpu_count: number;
  gpu_mean: number | null;
  gpu_p95: number | null;
  gpu_max: number | null;
  low_count: number;
  busy_count: number;
  memory_peak_mib: number | null;
  gpu_models: string[];
  gpu_uuids: string[];
  capacity_count: number;
  capacity_min_mib: number | null;
  capacity_max_mib: number | null;
  memory_pct_count: number;
  memory_peak_pct: number | null;
  packets_count: number;
  packets_mean: number | null;
  packets_peak: number | null;
  wait_count: number;
  wait_mean: number | null;
  wait_peak: number | null;
  step_count: number;
  step_p95: number | null;
  discards: number | null;
  timeouts: number | null;
};
export type Point = {
  timestamp: number;
  node_id: string;
  gpu_index: number;
  samples: number;
  gpu_count: number;
  gpu: number | null;
  gpu_min: number | null;
  gpu_max: number | null;
  memory: number | null;
  packets: number | null;
  wait: number | null;
  step: number | null;
};
export type Finding = {
  id: string;
  kind: "observation" | "measurement_gap";
  title: string;
  detail: string;
  evidence: string[];
  next_steps: string[];
  start: number | null;
  end: number | null;
};
export type Investigation = {
  training?: TrainingProgress | null;
  run_id: string;
  start: number;
  end: number;
  snapshot: number;
  bucket_seconds: number;
  samples: number;
  gpu_mean: number | null;
  low_pct: number | null;
  busy_pct: number | null;
  gpu_count: number;
  step_count: number;
  network_count: number;
  missing_sources: string[];
  peer_spread: {
    max_pp: number | null;
    paired_buckets: number;
    divergent_buckets: number;
    timestamp: number | null;
    threshold_pp: number;
  };
  sources: SourceSummary[];
  points: Point[];
  findings: Finding[];
  method_version: string;
};

export type TrainingSource = {
  training_session_id: string;
  rank: number;
  node_id: string;
};
export type RankProgress = TrainingSource & {
  event_count: number;
  valid_count: number;
  warmup_count: number;
  clock_adjusted_count: number;
  mean_ms: number | null;
  p95_ms: number | null;
  max_ms: number | null;
  measured_ms: number | null;
  items_processed: number | null;
  items_per_measured_second: number | null;
  first_completed_at: number;
  last_completed_at: number;
  timing_methods: string[];
};
export type TrainingProgress = {
  snapshot: number;
  event_count: number;
  valid_count: number;
  warmup_count: number;
  clock_adjusted_count: number;
  p95_ms: number | null;
  bucket_seconds: number;
  ranks: RankProgress[];
  missing_ranks: TrainingSource[];
  points: (TrainingSource & {
    timestamp: number;
    valid_count: number;
    mean_ms: number | null;
    max_ms: number | null;
  })[];
};

export type PredictionPage = {
  run_id: string;
  model: {
    model_version: string;
    feature_version: string;
    stage: "experimental";
    alerts_enabled: false;
  } | null;
  summary: {
    sample_count: number;
    processed_count: number;
    statuses: Record<string, number>;
    states: Record<string, number>;
  };
  queue: {
    pending: number;
    processing: number;
    failed: number;
    completed: number;
    oldest_pending_seconds: number | null;
  };
  items: {
    sample_id: string;
    node_id: string;
    gpu_index: number;
    measured_at: number;
    status: string;
    reason: string | null;
    predicted_state: string | null;
    probabilities: Record<string, number> | null;
    step_source: string | null;
    processed_at: number;
  }[];
  next_cursor: string | null;
};

export type Detection = {
  id: string;
  node_id: string;
  gpu_index: number;
  state: "ib_contention" | "allreduce_pause";
  first_at: number;
  last_at: number;
  observations: number;
  recovery: "observed" | "not_observed" | "ongoing";
  recovered_at: number | null;
  step_sources: string[];
};
export type HealthView = {
  run_id: string;
  mode: "live" | "replay";
  start: number;
  end: number;
  server_time: number;
  snapshot: number;
  model_version: string | null;
  minimum_duration_seconds: number;
  maximum_gap_seconds: number;
  bucket_seconds: number;
  bucket_count: number;
  sources: { node_id: string; gpu_index: number }[];
  buckets: {
    node_id: string;
    gpu_index: number;
    index: number;
    states: Record<string, number>;
  }[];
  detections: Detection[];
  detection_count: number;
  detections_truncated: boolean;
  notifications_enabled: false;
};

export type Incident = {
  run_id?: string;
  id: string;
  model_version: string;
  policy_version: string;
  node_id: string;
  gpu_index: number;
  fault: "ib_contention" | "allreduce_pause";
  status: "suspected" | "confirmed" | "recovered" | "stale" | "dismissed";
  first_at: number;
  last_at: number;
  last_abnormal_at: number;
  confirmed_at: number | null;
  recovered_at: number | null;
  evidence: {
    abnormal_observations: number;
    step_sources: string[];
    confirmation_context?: {
      windows: {
        seconds: number;
        observations: number;
        observed_span_seconds: number;
        states: Record<string, number>;
        statuses?: Record<string, number>;
      }[];
    };
  };
  acknowledged_at: number | null;
};
export type IncidentPage = {
  run_id: string;
  mode: "live" | "replay";
  server_time: number;
  items: Incident[];
  counts: Record<string, number>;
  total: number;
  truncated: boolean;
  pending_predictions: number;
  can_acknowledge?: boolean;
};
export type IncidentDetail = {
  incident: Incident;
  events: {
    id: string;
    kind: string;
    measured_at: number;
    recorded_at: number;
    detail: { reason: string };
  }[];
  event_count: number;
  events_truncated: boolean;
};

export type ClusterSource = {
  run_id: string;
  job_id: string;
  node_id: string;
  gpu_index: number;
  last_at: number | null;
  reporting: boolean;
  data_status: string;
  collection_state: string;
  gpu_util_pct: number | null;
  gpu_mem_used_mb: number | null;
  gpu_context: {
    memory_total_mib?: number | null;
    memory_quality?: string | null;
    model?: string | null;
  } | null;
  prediction: {
    status: string;
    predicted_state: string | null;
    reason: string | null;
    measured_at: number;
    model_version: string;
  } | null;
};
export type Workspace = {
  cluster_id: string;
  server_time: number;
  runs: Run[];
  sources: ClusterSource[];
  queue: {
    pending: number;
    processing: number;
    completed: number;
    failed: number;
  };
  truncated: boolean;
  incidents: IncidentPage;
};
export type History = {
  model_points: {
    run_id: string;
    node_id: string;
    gpu_index: number;
    timestamp: number;
    model_version: string;
    statuses: Record<string, number>;
    states: Record<string, number>;
  }[];
  start: number;
  end: number;
  bucket_seconds: number;
  sources: { run_id: string; node_id: string; gpu_index: number }[];
  points: {
    run_id: string;
    node_id: string;
    gpu_index: number;
    timestamp: number;
    observations: number;
    metrics: Record<
      string,
      {
        mean: number | null;
        min: number | null;
        max: number | null;
        count: number;
      }
    >;
  }[];
  training: {
    run_id: string;
    node_id: string;
    timestamp: number;
    mean_ms: number | null;
    max_ms: number | null;
    count: number;
  }[];
  evidence: {
    run_id: string;
    bucket_start: number;
    reasons: Record<string, boolean>;
  }[];
  truncated: boolean;
  note: string;
};

export type SchedulerNode = {
  node_id: string;
  aliases: string[];
  partitions: string[];
  states: string[];
  gpu_resources: string | null;
  configured_gpus: number | null;
  allocated_gpus: number | null;
  configured_cpus: number | null;
  allocated_cpus: number | null;
  scheduler_memory_mb: number | null;
  reserved_memory_mb: number | null;
  reported_free_memory_mb: number | null;
  reported_cpu_load: number | null;
  boot_at: number | null;
  reason: string | null;
};
export type SchedulerView = {
  cluster_id: string;
  server_time: number;
  status: "fresh" | "stale" | "missing" | "clock_skew";
  received_at: number | null;
  snapshot: {
    observed_at: number;
    controller_updated_at: number | null;
    dropped_snapshots: number;
    nodes: SchedulerNode[];
    jobs: Record<string, number> | null;
    pending_reasons: Record<string, number> | null;
  } | null;
  history: {
    timestamp: number;
    metrics: Record<
      string,
      {
        count: number;
        sum: number;
        min: number | null;
        max: number | null;
        mean: number | null;
      }
    >;
  }[];
};
