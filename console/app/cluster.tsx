"use client";

import { memo, useEffect, useMemo, useRef, useState } from "react";
import { Activity, ArrowUpRight, Database, Radio, Server } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { History, Run, RunPage, Workspace } from "../lib/types";
import { clock, sourceColor, sourceName } from "./charts";
import { RunAlerts } from "./alerts";
import { SchedulerPanel } from "./scheduler";
import { healthNames } from "./health";

const number = (value: number | null | undefined, unit = "") =>
  value == null
    ? "—"
    : `${Intl.NumberFormat("en", { maximumFractionDigits: 1, notation: "compact" }).format(value)}${unit}`;
const stamp = (value: number | null) =>
  value == null
    ? "never"
    : new Date(value * 1000).toISOString().replace("T", " ").slice(0, 19) +
      " UTC";
const key = (s: { run_id: string; node_id: string; gpu_index: number }) =>
  `${s.run_id}/${s.node_id}/${s.gpu_index}`;
const inspect = (node: string, start: number, end: number, runId?: string) => {
  location.href = `/?${new URLSearchParams({ run: runId || "", view: "overview", start: String(start), end: String(end) })}`;
};
async function request<T>(path: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(`/api/${path}`, { cache: "no-store", signal });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Telemetry is unavailable");
  return data;
}

const MetricChart = memo(function MetricChart({
  history,
  metric,
  title,
  unit,
  detail,
  step = false,
}: {
  history: History | null;
  metric: string;
  title: string;
  unit: string;
  detail: string;
  step?: boolean;
}) {
  const rows = useMemo(() => {
    if (!history) return [];
    const map = new Map<number, Record<string, number | null>>();
    for (
      let timestamp = history.start;
      timestamp < history.end;
      timestamp += history.bucket_seconds
    )
      map.set(timestamp, { timestamp });
    if (step) {
      for (const p of history.training) {
        const source = history.sources.find(
          (s) => s.run_id === p.run_id && s.node_id === p.node_id,
        );
        if (source) {
          const row = map.get(p.timestamp);
          if (row) row[key(source)] = metric === "max" ? p.max_ms : p.mean_ms;
        }
      }
    } else
      for (const p of history.points) {
        const row = map.get(p.timestamp);
        if (row) row[key(p)] = p.metrics[metric]?.mean ?? null;
      }
    return [...map.values()];
  }, [history, metric, step]);
  const sources = (history?.sources || []).filter(
    (s, index, all) =>
      !step ||
      all.findIndex((x) => x.run_id === s.run_id && x.node_id === s.node_id) ===
        index,
  );
  const hasData = rows.some((row) =>
    sources.some((source) => row[key(source)] != null),
  );
  return (
    <section className="panel chart-panel workspace-chart">
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          <p>{detail}</p>
        </div>
        <span className="chart-unit">{unit}</span>
      </div>
      <div className="chart-legend">
        {sources.map((s) => (
          <span key={key(s)}>
            <i style={{ background: sourceColor(s) }} />
            {sourceName(s)} · {s.run_id}
          </span>
        ))}
      </div>
      {!hasData ? (
        <div className="chart-empty">
          No measurements in this interval. Gaps are unknown.
        </div>
      ) : (
        <div className="chart-canvas">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={rows}
              syncId="cluster-metrics"
              margin={{ top: 8, right: 20, left: 4, bottom: 0 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
                stroke="#e7edf5"
              />
              <XAxis
                dataKey="timestamp"
                type="number"
                domain={[history!.start, history!.end]}
                tickFormatter={clock}
                minTickGap={50}
              />
              <YAxis
                domain={unit === "%" ? [0, 100] : [0, "auto"]}
                tickFormatter={(v) => number(v)}
              />
              <Tooltip
                labelFormatter={(v) => stamp(Number(v))}
                formatter={(v) =>
                  number(typeof v === "number" ? v : null, ` ${unit}`)
                }
              />
              {sources.map((s) => (
                <Line
                  key={key(s)}
                  name={`${sourceName(s)} · ${s.run_id}`}
                  dataKey={key(s)}
                  stroke={sourceColor(s)}
                  strokeWidth={1.8}
                  dot={{ r: 1.3, strokeWidth: 0, fill: sourceColor(s) }}
                  activeDot={{ r: 3 }}
                  isAnimationActive={false}
                  connectNulls={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
});

const ModelTimeline = memo(function ModelTimeline({
  history,
}: {
  history: History | null;
}) {
  if (!history) return null;
  const versions = [
    ...new Set(history.model_points?.map((p) => p.model_version) || []),
  ];
  const color = (point: History["model_points"][number] | undefined) =>
    !point
      ? "#e4e9f0"
      : point.states.ib_contention
        ? "#d86d84"
        : point.states.allreduce_pause
          ? "#e5b558"
          : Object.keys(point.statuses).some((status) => status !== "predicted")
            ? "#a7b4ca"
            : point.states.healthy
              ? "#6aaf9d"
              : "#e4e9f0";
  return (
    <section className="panel workspace-inventory">
      <h2>Model evidence over time</h2>
      <p>
        Green: healthy labels · red: Label 2 / IB contention · amber: pause ·
        slate: incomplete model inputs · gray: no outputs. A colored bucket
        records observations, not a claim of continuous health.
      </p>
      {!versions.length && <p>No model outputs in this interval.</p>}
      {versions.map((version) => (
        <div key={version}>
          <p>Model: {version}</p>
          {history.sources.map((source) => (
            <div className="model-timeline-row" key={key(source)}>
              <span>
                {sourceName(source)}
                <small>{source.run_id}</small>
              </span>
              <div className="model-timeline-cells">
                {Array.from(
                  {
                    length: Math.ceil(
                      (history.end - history.start) / history.bucket_seconds,
                    ),
                  },
                  (_, index) => {
                    const timestamp =
                      history.start + index * history.bucket_seconds;
                    const point = history.model_points.find(
                      (p) =>
                        key(p) === key(source) &&
                        p.model_version === version &&
                        p.timestamp === timestamp,
                    );
                    return (
                      <a
                        key={timestamp}
                        aria-label={`${sourceName(source)} ${stamp(timestamp)} ${point ? JSON.stringify(point.states) : "no model output"}`}
                        title={`${stamp(timestamp)} · ${point ? JSON.stringify({ states: point.states, statuses: point.statuses }) : "No model output"}`}
                        style={{ background: color(point) }}
                        href={`/?${new URLSearchParams({ run: source.run_id, view: "overview", start: String(timestamp), end: String(timestamp + history.bucket_seconds) })}`}
                      />
                    );
                  },
                )}
              </div>
            </div>
          ))}
        </div>
      ))}
    </section>
  );
});

export default function Cluster() {
  const [workspace, setWorkspace] = useState<Workspace | null>(null),
    [historyResult, setHistoryResult] = useState<{
      scope: string;
      data: History;
    } | null>(null);
  const [error, setError] = useState(""),
    [seriesError, setSeriesError] = useState("");
  const [job, setJob] = useState(""),
    [node, setNode] = useState(""),
    [seconds, setSeconds] = useState(1800),
    [revision, setRevision] = useState(0);
  const [scheduler, setScheduler] = useState(false);
  const [archived, setArchived] = useState(false),
    [archiveRuns, setArchiveRuns] = useState<Run[]>([]),
    [archiveCursor, setArchiveCursor] = useState<string | null>(null);
  useEffect(() => {
    const query = new URLSearchParams(location.search);
    setScheduler(query.get("view") === "nodes");
    const saved = query.get("history");
    if (saved) {
      setJob(saved);
      setArchived(true);
      setSeconds(86400);
    }
  }, []);
  useEffect(() => {
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        setWorkspace(await request<Workspace>("cluster", abort.signal));
        setError("");
      } catch (e) {
        if (!abort.signal.aborted) setError((e as Error).message);
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(load, 5000);
      }
    };
    load();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [revision]);
  useEffect(() => {
    if (!archived) return;
    const abort = new AbortController();
    request<RunPage>(
      `runs${archiveCursor ? `?cursor=${encodeURIComponent(archiveCursor)}` : ""}`,
      abort.signal,
    )
      .then((page) => {
        setArchiveRuns(page.items);
        if (!job && page.items.length) setJob(page.items[0].run_id);
        setArchiveCursorNext(page.next_cursor);
      })
      .catch((e) => {
        if (!abort.signal.aborted) setSeriesError(e.message);
      });
    return () => abort.abort();
  }, [archived, archiveCursor]);
  const [archiveCursorNext, setArchiveCursorNext] = useState<string | null>(
    null,
  );
  const runs = archived ? archiveRuns : workspace?.runs || [];
  const selected = runs.find((r) => r.run_id === job);
  const workspaceReady = workspace !== null;
  const serverTime = useRef(0);
  useEffect(() => {
    serverTime.current = workspace?.server_time ?? 0;
  }, [workspace?.server_time]);
  const archiveEnd =
    archived && selected
      ? (selected.last_measurement_at ?? selected.last_received_at) + 0.001
      : null;
  const historyScope = JSON.stringify([
    job,
    node,
    seconds,
    archived,
    archiveEnd,
  ]);
  const history =
    historyResult?.scope === historyScope ? historyResult.data : null;

  useEffect(() => {
    if (!archived || !job || archiveRuns.some((r) => r.run_id === job)) return;
    const abort = new AbortController();
    request<{ run: Run }>(`runs/${encodeURIComponent(job)}`, abort.signal)
      .then(({ run }) =>
        setArchiveRuns((old) =>
          old.some((r) => r.run_id === run.run_id) ? old : [run, ...old],
        ),
      )
      .catch((e) => {
        if (!abort.signal.aborted) setSeriesError(e.message);
      });
    return () => abort.abort();
  }, [archived, job, archiveRuns]);
  useEffect(() => {
    if (!workspaceReady || (archived && archiveEnd === null)) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      const end = archived ? archiveEnd! : serverTime.current;
      const query = new URLSearchParams({
        start: String(Math.max(0, end - seconds)),
        end: String(end),
      });
      if (node) query.set("node_id", node);
      try {
        const result = await request<History>(
          `${job ? `runs/${encodeURIComponent(job)}` : "cluster"}/history?${query}`,
          abort.signal,
        );
        if (!abort.signal.aborted) {
          setHistoryResult({ scope: historyScope, data: result });
          setSeriesError("");
        }
      } catch (e) {
        if (!abort.signal.aborted) {
          setSeriesError((e as Error).message);
        }
      }
      if (!abort.signal.aborted && !archived) timer = setTimeout(load, 5000);
    };
    load();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [
    workspaceReady,
    historyScope,
    archiveEnd,
    job,
    node,
    seconds,
    archived,
    revision,
  ]);
  const sources = (workspace?.sources || []).filter(
    (s) => (!job || s.run_id === job) && (!node || s.node_id === node),
  );
  const reporting = sources.filter((s) => s.reporting && !error);
  const deviceCount = new Set(
    reporting.map((s) => `${s.node_id}/${s.gpu_index}`),
  ).size;
  const jobsReporting = new Set(reporting.map((s) => s.run_id)).size;
  const nodesReporting = new Set(reporting.map((s) => s.node_id)).size;
  const classified = reporting.filter(
    (s) =>
      s.prediction?.status === "predicted" &&
      workspace &&
      workspace.server_time - s.prediction.measured_at >= -1 &&
      workspace.server_time - s.prediction.measured_at <= 15,
  );
  const unhealthy = classified.filter(
    (s) => s.prediction?.predicted_state !== "healthy",
  );
  const util = reporting.flatMap((s) =>
    s.gpu_util_pct == null ? [] : [s.gpu_util_pct],
  );
  const mean = util.length
    ? util.reduce((a, b) => a + b, 0) / util.length
    : null;
  const backlog = workspace
    ? workspace.queue.pending + workspace.queue.processing
    : 0;
  const active =
    workspace?.incidents.items.filter(
      (i) =>
        i.status === "confirmed" &&
        workspace.server_time - i.last_at >= -1 &&
        workspace.server_time - i.last_at <= 10,
    ).length || 0;
  const status = error
    ? "Connection unavailable"
    : !deviceCount
      ? "No collectors reporting"
      : workspace?.queue.failed
        ? "Processing needs attention"
        : active
          ? "Confirmed model incident"
          : unhealthy.length
            ? "Abnormal model observations"
            : classified.length < reporting.length
              ? "Metrics live · model coverage incomplete"
              : "Reporting GPUs have healthy model labels";
  const narrative = error
    ? "Current cluster state is unknown. Check the API and database; the console will retry."
    : !deviceCount
      ? "There is no current GPU feed in this scope. Start a monitored Slurm workload to see live metrics. Saved captures remain available in History."
      : `${deviceCount} allocated GPU${deviceCount === 1 ? "" : "s"} reporting across ${jobsReporting} job${jobsReporting === 1 ? "" : "s"}. ${classified.length} of ${reporting.length} reporting sources have a current classification. ${backlog} batches await processing.`;
  const nodes = [
    ...new Set(
      (selected?.sources || workspace?.sources || []).map((s) => s.node_id),
    ),
  ].sort();
  return (
    <div className="cluster-shell">
      <aside className="cluster-sidebar">
        <a className="brand" href="/">
          <span className="brand-mark">
            <Activity size={21} />
          </span>
          LENS
        </a>
        <span className="workspace-eyebrow">CLUSTER OBSERVABILITY</span>
        <nav aria-label="Workspace navigation">
          <button
            className={!archived && !scheduler ? "selected" : ""}
            onClick={() => {
              setArchived(false);
              setScheduler(false);
              setJob("");
              setNode("");
            }}
          >
            <Radio size={17} />
            Live GPU & ML
          </button>
          <button
            className={scheduler ? "selected" : ""}
            onClick={() => {
              setScheduler(true);
              setArchived(false);
            }}
          >
            <Server size={17} />
            All nodes
          </button>
          <button
            className={archived ? "selected" : ""}
            onClick={() => {
              setArchived(true);
              setScheduler(false);
              setJob(workspace?.runs[0]?.run_id || "");
              setNode("");
            }}
          >
            <Database size={17} />
            History & evidence
          </button>
          <a href="/?view=jobs">
            <Server size={17} />
            Job investigations
            <ArrowUpRight size={14} />
          </a>
        </nav>
        <p className="sidebar-note">
          Allocation-scoped monitoring
          <br />
          SJSU · experimental model
          <br />
          Shared Slurm GPU nodes
        </p>
      </aside>
      <main className="cluster-main">
        <header className="workspace-header">
          <div>
            <div className="workspace-eyebrow">
              INFRASTRUCTURE / {workspace?.cluster_id || "CONNECTING"}
            </div>
            <h1>
              {scheduler
                ? "All nodes"
                : archived
                  ? "Cluster history"
                  : "Live cluster workspace"}
            </h1>
            <p>
              {scheduler
                ? "Scheduler-reported inventory, allocations and availability."
                : "Live GPU measurements, ML classifications and incident alerts."}
            </p>
          </div>
          <div className="workspace-live" hidden={scheduler}>
            <span
              className={
                deviceCount && !error && !archived ? "live-dot" : "offline-dot"
              }
            />
            {archived
              ? "Recorded history"
              : error
                ? "Reconnecting"
                : "Auto refresh · 5s"}
            <small>Updated {stamp(workspace?.server_time || null)}</small>
          </div>
        </header>
        {scheduler && (
          <SchedulerPanel
            sources={error ? [] : workspace?.sources || []}
            serverTime={workspace?.server_time || 0}
          />
        )}
        <div hidden={scheduler}>
          <div className="workspace-section">
            <div>
              <h2>
                {archived ? "Saved job history" : "Detailed workload telemetry"}
              </h2>
              <p>
                Measured GPU/InfiniBand/training data from authorized job
                collectors
              </p>
            </div>
          </div>
          <div className="workspace-toolbar">
            <label>
              Job
              <select
                aria-label="Job"
                value={job}
                onChange={(e) => {
                  setJob(e.target.value);
                  setNode("");
                }}
              >
                {!archived && <option value="">All observed live jobs</option>}
                {archived && !runs.length && (
                  <option value="">No saved jobs</option>
                )}
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.mode}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Node
              <select
                aria-label="Node"
                value={node}
                onChange={(e) => setNode(e.target.value)}
              >
                <option value="">All nodes</option>
                {nodes.map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <label>
              Time window
              <select
                aria-label="Time window"
                value={seconds}
                onChange={(e) => setSeconds(Number(e.target.value))}
              >
                <option value={900}>Last 15 minutes</option>
                <option value={1800}>Last 30 minutes</option>
                <option value={3600}>Last hour</option>
                <option value={21600}>Last 6 hours</option>
                <option value={86400}>Last 24 hours</option>
                <option value={7 * 86400}>Last 7 days</option>
                <option value={31 * 86400}>Last 31 days</option>
              </select>
            </label>
            <button
              className="button"
              onClick={() => setRevision((x) => x + 1)}
            >
              Refresh now
            </button>
            {archived && archiveCursorNext && (
              <button
                className="button"
                onClick={() => {
                  setArchiveCursor(archiveCursorNext);
                  setJob("");
                }}
              >
                Older jobs
              </button>
            )}
            {archived && archiveCursor && (
              <button
                className="button"
                onClick={() => {
                  setArchiveCursor(null);
                  setJob("");
                }}
              >
                Newest jobs
              </button>
            )}
          </div>
          {!archived && (
            <>
              <section
                className="allocation-coverage"
                aria-label="Monitoring coverage"
              >
                <strong>Allocation coverage</strong>
                <span>
                  {error || !workspace
                    ? "Current node coverage unknown"
                    : `${nodesReporting} reporting node${nodesReporting === 1 ? "" : "s"} · ${deviceCount} GPU${deviceCount === 1 ? "" : "s"} in this scope`}
                </span>
                <p>
                  Detailed GPU/IB collectors cover allocated jobs only. The All
                  nodes view provides secondary scheduler inventory; it does not
                  supply GPU activity or model diagnoses.
                </p>
              </section>
              <section
                className={`workspace-status ${deviceCount && !error ? "reporting" : "quiet"}`}
                aria-live="polite"
              >
                <Radio size={22} />
                <div>
                  <h2>{status}</h2>
                  <p>{narrative}</p>
                  {!deviceCount && !error && (
                    <code>
                      scripts/start_monitoring.sh -- &lt;your workload
                      command&gt;
                    </code>
                  )}
                </div>
              </section>
              <div className="workspace-stats">
                {[
                  [
                    "Reporting GPUs",
                    error ? "—" : String(deviceCount),
                    "Observed allocated devices",
                  ],
                  [
                    "Collecting jobs",
                    error ? "—" : String(jobsReporting),
                    "Currently delivering telemetry",
                  ],
                  [
                    "GPU activity",
                    number(error ? null : mean, "%"),
                    "Mean kernel activity · not efficiency",
                  ],
                  [
                    "Current model labels",
                    error ? "—" : `${classified.length}/${reporting.length}`,
                    "Unknown inputs are never healthy",
                  ],
                  [
                    "Confirmed incidents",
                    error ? "—" : String(active),
                    "Recent sustained model evidence",
                  ],
                  [
                    "Cluster backlog",
                    error ? "—" : String(backlog),
                    `${workspace?.queue.failed || 0} failed · all observed live jobs`,
                  ],
                ].map(([title, value, description]) => (
                  <section className="panel workspace-stat" key={title}>
                    <span>{title}</span>
                    <strong>{value}</strong>
                    <small>{description}</small>
                  </section>
                ))}
              </div>
              <RunAlerts runId="cluster" cluster onInspect={inspect} />
            </>
          )}
          {archived && (
            <section className="workspace-status quiet">
              <Database size={22} />
              <div>
                <h2>
                  Historical measurements · {selected?.run_id || "select a job"}
                </h2>
                <p>
                  Time windows end at the selected job’s last measurement.
                  Normal detail is retained for 24 hours; five-minute summaries
                  and Label 2/incident evidence have no automatic expiry.
                </p>
                {selected && (
                  <a
                    href={`/?run=${encodeURIComponent(selected.run_id)}&view=overview`}
                  >
                    Investigate retained raw evidence →
                  </a>
                )}
              </div>
            </section>
          )}
          {(error || seriesError) && (
            <p role="alert" className="retention-notice">
              {error || seriesError}
              {history &&
                seriesError &&
                " Charts show the last successful update."}
            </p>
          )}
          {(workspace?.truncated || history?.truncated) && (
            <p role="status">
              This view is capped. Narrow the job or node filter for complete
              coverage.
            </p>
          )}
          <div className="workspace-section">
            <div>
              <h2>Resources & interconnect</h2>
              <p>
                {history
                  ? `${stamp(history.start)} — ${stamp(history.end)} · ${history.bucket_seconds}s buckets`
                  : "Waiting for telemetry"}{" "}
                · aligned UTC time axes
              </p>
            </div>
            <span>Gaps = unknown</span>
          </div>
          <div className="workspace-charts">
            <MetricChart
              history={history}
              metric="gpu_util_pct"
              title="GPU activity"
              unit="%"
              detail="Mean kernel activity for each allocated GPU"
            />
            <MetricChart
              history={history}
              metric="gpu_memory_pct"
              title="GPU memory used"
              unit="%"
              detail="Used / measured capacity; unknown capacity stays blank"
            />
            <MetricChart
              history={history}
              metric="packet_rate"
              title="InfiniBand transmit packets"
              unit="packets/s"
              detail="Counter delta / actual polling interval"
            />
            <MetricChart
              history={history}
              metric="wait_rate"
              title="InfiniBand transmit wait"
              unit="ticks/s"
              detail="Native counter units; inspect rising waits alongside step time"
            />
            <MetricChart
              history={history}
              metric="mean"
              step
              title="Completed training steps · mean"
              unit="ms"
              detail="Valid GPU-completed steps; warmup and clock-adjusted records excluded"
            />
            <MetricChart
              history={history}
              metric="max"
              step
              title="Completed training steps · maximum"
              unit="ms"
              detail="Longest observed valid step per bucket; not a P95 estimate"
            />
          </div>
          <ModelTimeline history={history} />
          {!archived && (
            <section className="panel workspace-inventory">
              <div className="panel-heading">
                <div>
                  <h2>Collector & model coverage</h2>
                  <p>
                    Only authorized job sources are known. This is not the full
                    SJSU hardware inventory.
                  </p>
                </div>
              </div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Source / job</th>
                      <th>Collection</th>
                      <th>GPU activity</th>
                      <th>Memory used</th>
                      <th>Model result</th>
                      <th>Last measurement</th>
                      <th>Evidence</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sources.slice(0, 24).map((s) => (
                      <tr key={key(s)}>
                        <td>
                          <b>{sourceName(s)}</b>
                          <small>{s.run_id}</small>
                        </td>
                        <td>
                          <span
                            className={
                              s.reporting && !error
                                ? "status-tag live"
                                : "status-tag"
                            }
                          >
                            {error
                              ? "unknown"
                              : s.reporting
                                ? "reporting"
                                : s.collection_state === "stopped"
                                  ? "completed"
                                  : s.collection_state === "failed"
                                    ? "failed"
                                    : s.data_status === "clock_skew"
                                      ? "clock skew"
                                      : "no current feed"}
                          </span>
                        </td>
                        <td>
                          {s.reporting && !error
                            ? number(s.gpu_util_pct, "%")
                            : "—"}
                        </td>
                        <td>
                          {s.reporting && !error
                            ? number(s.gpu_mem_used_mb, " MiB")
                            : "—"}
                        </td>
                        <td>
                          {error || !s.reporting
                            ? "No current classification"
                            : s.prediction &&
                                workspace &&
                                (workspace.server_time -
                                  s.prediction.measured_at >
                                  15 ||
                                  workspace.server_time -
                                    s.prediction.measured_at <
                                    -1)
                              ? "No current classification"
                              : s.prediction?.status === "predicted"
                                ? healthNames[
                                    s.prediction
                                      .predicted_state as keyof typeof healthNames
                                  ] || s.prediction.predicted_state
                                : s.prediction?.status?.replaceAll("_", " ") ||
                                  "Awaiting model"}
                          <small>
                            {s.reporting &&
                              s.prediction?.reason?.replaceAll("_", " ")}
                          </small>
                        </td>
                        <td>{stamp(s.last_at)}</td>
                        <td>
                          <a
                            href={`/?run=${encodeURIComponent(s.run_id)}&view=overview`}
                          >
                            Inspect →
                          </a>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {!sources.length && (
                <p className="chart-empty">
                  No live job sources have been registered in this scope.
                </p>
              )}
              {sources.length > 24 && (
                <p>
                  Showing 24 sources. Choose a job or node to narrow coverage.
                </p>
              )}
            </section>
          )}
          {!!history?.evidence.length && (
            <section className="panel workspace-evidence">
              <h2>Protected evidence</h2>
              <p>
                Detailed Label 2 and incident context is retained across all
                sources in the same job window.
              </p>
              {history.evidence.map((e) => (
                <a
                  key={`${e.run_id}/${e.bucket_start}`}
                  href={`/?${new URLSearchParams({ run: e.run_id, view: "overview", start: String(e.bucket_start), end: String(e.bucket_start + 300) })}`}
                >
                  {e.run_id} · {stamp(e.bucket_start)} · inspect 5-minute
                  evidence →
                </a>
              ))}
            </section>
          )}
          <footer className="workspace-footer">
            {history?.note ||
              "Metrics update while an authorized collector is running."}{" "}
            Actions: persist incidents, alert users and retain evidence. Job
            remediation is not enabled.
          </footer>
        </div>
      </main>
    </div>
  );
}
