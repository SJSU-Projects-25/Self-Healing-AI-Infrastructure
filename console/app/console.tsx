"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  ArrowUpRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Cpu,
  Database,
  FileText,
  LayoutDashboard,
  ListFilter,
  Network,
  Radio,
  RefreshCw,
  Search,
  Server,
  Settings2,
  Shield,
  SlidersHorizontal,
  TriangleAlert,
  X,
} from "lucide-react";
import type { Finding, Investigation, Run, RunPage } from "../lib/types";
import { ActivityMap, sourceColor, sourceName, Timeline } from "./charts";
import { Inventory, memoryCapacity } from "./inventory";
import { TrainingPanel } from "./training";
import { IncidentPanel } from "./incidents";
import { PredictionsPanel } from "./predictions";
import { HealthPanel, useHealth } from "./health";
import { RunAlerts } from "./alerts";

type View = "overview" | "jobs" | "coverage";
type Window = [number, number];
const pct = (n: number | null | undefined) =>
  n === null || n === undefined ? "—" : n.toFixed(1);
const count = (n: number) => n.toLocaleString();
const numeric = (n: number | null) =>
  n === null
    ? "—"
    : Intl.NumberFormat("en", {
        notation: "compact",
        maximumFractionDigits: 1,
      }).format(n);
const stamp = (n: number) =>
  new Date(n * 1000).toISOString().replace("T", " ").slice(0, 19);
const duration = (n: number) =>
  n >= 3600
    ? `${Math.floor(n / 3600)}h ${Math.floor((n % 3600) / 60)}m`
    : n >= 60
      ? `${Math.floor(n / 60)}m ${Math.floor(n % 60)}s`
      : `${n.toFixed(0)}s`;
function age(timestamp: number | null) {
  if (!timestamp) return "Never received";
  const seconds = Math.max(0, Date.now() / 1000 - timestamp);
  return seconds < 15 ? "just now" : `${duration(seconds)} ago`;
}
function capture(run: Run): Window {
  const end = (run.last_measurement_at ?? Date.now() / 1000) + 0.001;
  return [Math.max(run.first_measurement_at ?? end - 300, end - 86400), end];
}
async function request<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api/${path}`, { signal, cache: "no-store" });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Unable to load telemetry");
  return data as T;
}

export default function Console() {
  const [runs, setRuns] = useState<Run[]>([]),
    [serverTime, setServerTime] = useState(0),
    [selected, setSelected] = useState("");
  const [view, setView] = useState<View>("overview"),
    [range, setRange] = useState<Window | null>(null),
    [node, setNode] = useState("");
  const [dataScope, setDataScope] = useState("");
  const scope = `${selected}|${range?.[0]}|${range?.[1]}|${node}`;
  const [data, setData] = useState<Investigation | null>(null),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true);
  const [live, setLive] = useState(false),
    [revision, setRevision] = useState(0),
    [search, setSearch] = useState("");
  const [cursors, setCursors] = useState<(string | null)[]>([null]),
    [nextCursor, setNextCursor] = useState<string | null>(null);
  const [finding, setFinding] = useState<Finding | null>(null),
    [rangeOpen, setRangeOpen] = useState(false),
    [draft, setDraft] = useState<[string, string]>(["", ""]);
  const health = useHealth(selected, range?.[0], range?.[1], node, revision);
  const drawerRef = useRef<HTMLElement>(null);
  const run = runs.find((value) => value.run_id === selected) ?? null;
  useEffect(() => {
    const abort = new AbortController();
    setError("");
    request<RunPage>(
      `runs${cursors.at(-1) ? `?cursor=${encodeURIComponent(cursors.at(-1)!)}` : ""}`,
      abort.signal,
    )
      .then(async (page) => {
        const requested = new URLSearchParams(location.search).get("run");
        if (
          cursors.length === 1 &&
          requested &&
          !page.items.some((r) => r.run_id === requested)
        ) {
          const detail = await request<{ run: Run }>(
            `runs/${encodeURIComponent(requested)}`,
            abort.signal,
          );
          page.items = [detail.run, ...page.items];
        }
        if (abort.signal.aborted) return;
        setRuns(page.items);
        setServerTime(page.server_time);
        setNextCursor(page.next_cursor);
        setSelected((old) =>
          page.items.some((r) => r.run_id === old)
            ? old
            : (page.items.find(
                (r) =>
                  r.run_id === new URLSearchParams(location.search).get("run"),
              )?.run_id ??
              page.items[0]?.run_id ??
              ""),
        );
        const requestedView = new URLSearchParams(location.search).get("view");
        if (["jobs", "coverage"].includes(requestedView || ""))
          setView(requestedView as View);
        if (!page.items.length) setLoading(false);
      })
      .catch((e) => {
        if (!abort.signal.aborted) {
          setError(e.message);
          setLoading(false);
        }
      });
    return () => abort.abort();
  }, [revision, cursors]);
  useEffect(() => {
    const r = runs.find((r) => r.run_id === selected);
    if (r) {
      const params = new URLSearchParams(location.search);
      const start = Number(params.get("start")),
        end = Number(params.get("end"));
      setRange(
        params.has("start") &&
          Number.isFinite(start) &&
          Number.isFinite(end) &&
          start >= 0 &&
          end > start &&
          end - start <= 86400
          ? [start, end]
          : capture(r),
      );
      setNode("");
      setLive(false);
      setFinding(null);
    }
  }, [selected]);
  useEffect(() => {
    if (selected) {
      const url = new URL(location.href);
      url.searchParams.set("run", selected);
      url.searchParams.set("view", view);
      history.replaceState(null, "", url);
    }
  }, [selected, view]);
  useEffect(() => {
    if (!selected || !range) return;
    const abort = new AbortController();
    setLoading(true);
    setError("");
    const query = new URLSearchParams({
      start: String(range[0]),
      end: String(range[1]),
      bins: "120",
    });
    if (node) query.set("node_id", node);
    const timer = setTimeout(
      () =>
        request<Investigation>(
          `runs/${encodeURIComponent(selected)}/investigation?${query}`,
          abort.signal,
        )
          .then((value) => {
            setData(value);
            setDataScope(scope);
            setLoading(false);
          })
          .catch((e) => {
            if (!abort.signal.aborted) {
              setError(e.message);
              setLoading(false);
            }
          }),
      100,
    );
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [selected, range, node, revision]);
  useEffect(() => {
    if (!live || !selected) return;
    let cancelled = false;
    const update = () =>
      request<{ server_time: number; run: Run }>(
        `runs/${encodeURIComponent(selected)}`,
      )
        .then((detail) => {
          if (!cancelled) {
            setRuns((old) =>
              old.map((r) => (r.run_id === detail.run.run_id ? detail.run : r)),
            );
            setServerTime(detail.server_time);
            setRange([
              Math.max(0, detail.server_time - 300),
              detail.server_time,
            ]);
          }
        })
        .catch((e) => {
          if (!cancelled) setError(e.message);
        });
    update();
    const timer = setInterval(update, 5000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [live, selected]);
  useEffect(() => {
    if (range)
      setDraft(
        range.map((n) => new Date(n * 1000).toISOString().slice(0, 23)) as [
          string,
          string,
        ],
      );
  }, [range, rangeOpen]);
  useEffect(() => {
    if (!finding) return;
    const previous = document.activeElement as HTMLElement | null;
    const oldOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const frame = requestAnimationFrame(() => drawerRef.current?.focus());
    const keydown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setFinding(null);
      }
      if (event.key === "Tab") {
        const targets = drawerRef.current?.querySelectorAll<HTMLElement>(
          'button:not([disabled]),a[href],input:not([disabled]),[tabindex="0"]',
        );
        if (!targets?.length) return;
        const first = targets[0],
          last = targets[targets.length - 1];
        if (
          event.shiftKey &&
          (document.activeElement === first ||
            document.activeElement === drawerRef.current)
        ) {
          event.preventDefault();
          last.focus();
        } else if (
          !event.shiftKey &&
          (document.activeElement === last ||
            document.activeElement === drawerRef.current)
        ) {
          event.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", keydown);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener("keydown", keydown);
      document.body.style.overflow = oldOverflow;
      if (previous?.isConnected) previous.focus();
    };
  }, [finding]);
  const zoom = useCallback((start: number, end: number) => {
    if (end - start >= 0.001 && end - start <= 86400) {
      setLive(false);
      setRange([start, end]);
    }
  }, []);
  const reset = () => {
    if (run) {
      setLive(false);
      setRange(capture(run));
      setNode("");
    }
  };
  const current =
    !error && data?.run_id === selected && dataScope === scope ? data : null;
  const nodes = useMemo(
    () => [
      ...new Set([
        ...(run?.sources.map((s) => s.node_id) ?? []),
        ...(run?.training_sources?.map((s) => s.node_id) ?? []),
      ]),
    ],
    [run],
  );
  const isCapture =
    !!run &&
    !!range &&
    Math.abs(range[0] - capture(run)[0]) < 0.1 &&
    Math.abs(range[1] - capture(run)[1]) < 0.1;
  const observedGPUs =
    current?.sources.filter((s) => s.gpu_index >= 0).length ?? 0;
  const expectedGPUs =
    run?.sources.filter(
      (s) => s.gpu_index >= 0 && (!node || node === s.node_id),
    ).length ?? 0;
  const choose = (id: string) => {
    setSelected(id);
    setView("overview");
  };
  const exportReport = () => {
    if (!current || !run) return;
    const blob = new Blob(
      [
        JSON.stringify(
          {
            run,
            investigation: current,
            scope:
              "Observed allocation; no causal model or lifecycle inference",
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `lens-${run.run_id}-evidence.json`;
    a.click();
    URL.revokeObjectURL(url);
  };
  const fullDate = run?.first_measurement_at
    ? new Date(run.first_measurement_at * 1000).toISOString().slice(0, 10)
    : "";
  const coverages = current
    ? [
        {
          name: "GPU activity",
          count: current.gpu_count,
          detail:
            "Kernel activity reported by the GPU. Does not measure SM occupancy or model efficiency.",
          action: "Available from the existing poller.",
        },
        {
          name: "GPU memory capacity",
          count: current.sources.reduce(
            (total, source) => total + source.capacity_count,
            0,
          ),
          detail:
            "Capacity reported beside the sample. Memory percentages require reliable used and total values from the same observation.",
          action:
            "Enable telemetry-v2 on new captures. Older uploads retain unknown device context.",
        },
        {
          name: "Node-port packet rate",
          count: current.network_count,
          detail:
            "Transmit packets divided by each sample’s measured polling interval. Port traffic may include other jobs.",
          action:
            "Add device/port identity and allocation ownership for stronger attribution.",
        },
        {
          name: "Completed-step timing",
          count: current.training?.valid_count ?? 0,
          completedSteps: true,
          detail:
            "Distinct completed steps are keyed by training session, rank and sequence. Warmup and clock-adjusted events are excluded from steady statistics.",
          action:
            "Record completed-step duration and completion time per rank.",
        },
      ]
    : [];
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark">L</span>LENS
          <span className="brand-tag">OBSERVE</span>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace">
          <span className="workspace-avatar">
            <Server size={13} />
          </span>
          <div>
            {run?.cluster_id.toUpperCase() || "HPC workspace"}
            <small>Observed infrastructure</small>
          </div>
        </div>
        <div className="nav-label">OPERATIONS</div>
        <button
          onClick={() => setView("overview")}
          className={`nav-item ${view === "overview" ? "active" : ""}`}
        >
          <LayoutDashboard size={16} /> Overview
        </button>
        <button
          onClick={() => setView("jobs")}
          className={`nav-item ${view === "jobs" ? "active" : ""}`}
        >
          <Database size={16} /> Job captures{" "}
          <span className="nav-count">{runs.length}</span>
        </button>
        <button
          onClick={() => setView("coverage")}
          className={`nav-item ${view === "coverage" ? "active" : ""}`}
        >
          <Settings2 size={16} /> Instrumentation
        </button>
        <div className="sidebar-note">
          <Shield size={14} />
          <div>
            Evidence-led analysis
            <small>
              Observations are separate from causes and predictions.
            </small>
          </div>
        </div>
        <a
          className="legacy-link"
          href="http://127.0.0.1:8501"
          target="_blank"
          rel="noreferrer"
        >
          Recorded-data explorer <ArrowUpRight size={12} />
        </a>
        <div className="sidebar-footer">
          <span
            className={`status-dot ${run?.data_status === "fresh" ? "green" : ""}`}
          />
          {run?.data_status === "fresh"
            ? "Telemetry receiving"
            : "Historical workspace"}
          <small>Local · read-only console</small>
        </div>
      </aside>
      <main>
        <a className="text-button" href="/">
          ← Live cluster workspace
        </a>
        {run?.compacted_before != null && (
          <p className="retention-notice">
            Ordinary detail before {stamp(run.compacted_before)} UTC has been
            summarized. These investigation charts show retained raw evidence
            only.{" "}
            <a href={`/?history=${encodeURIComponent(run.run_id)}`}>
              Open complete summary history
            </a>
            .
          </p>
        )}

        <header className="topbar">
          <span>
            Infrastructure <ChevronRight size={12} />{" "}
            <b>{run?.cluster_id ?? "Workspace"}</b> <ChevronRight size={12} />{" "}
            {view === "overview"
              ? "Overview"
              : view === "jobs"
                ? "Job captures"
                : "Instrumentation"}
          </span>
          <div className="topbar-right">
            <span className="pill">
              <span className="status-dot" /> Local workspace
            </span>
            <span className="avatar" aria-label="Local operator">
              OP
            </span>
          </div>
        </header>
        <div className="content">
          <div className="page-heading">
            <div>
              <div className="eyebrow">
                GPU INFRASTRUCTURE /{" "}
                {view === "jobs"
                  ? "CAPTURES"
                  : view === "coverage"
                    ? "DATA COVERAGE"
                    : "ALLOCATION OVERVIEW"}
              </div>
              <h1>
                {view === "overview"
                  ? "See the work. Find the signal."
                  : view === "jobs"
                    ? "A clear record of every capture."
                    : "Know what your evidence can tell you."}
              </h1>
              <p>
                {view === "overview"
                  ? "Compare peers, investigate changes, and see where more evidence is needed."
                  : view === "jobs"
                    ? "Measurements received for your workspace. Capture status is separate from scheduler job status."
                    : "Measured signals, missing context, and the instrumentation that makes diagnosis possible."}
              </p>
            </div>
            <button
              className="button secondary"
              onClick={exportReport}
              disabled={!current}
            >
              <ArrowDownToLine size={14} /> Export evidence
            </button>
          </div>
          {error && (
            <div className="notice error" role="alert">
              <TriangleAlert size={16} />
              <div>
                <strong>Telemetry could not be loaded</strong>
                <p>{error}</p>
              </div>
              <button
                className="text-button"
                onClick={() => setRevision((r) => r + 1)}
              >
                Retry
              </button>
            </div>
          )}
          {!runs.length && !loading && !error && (
            <div className="empty-state">
              <Database />
              <h2>No captures received</h2>
              <p>
                Once a collector publishes measurements, its job and allocation
                will appear here.
              </p>
              <button
                className="button"
                onClick={() => setRevision((r) => r + 1)}
              >
                Refresh captures
              </button>
            </div>
          )}
          {run && (
            <>
              <div className="capture-bar">
                <div className="capture-select">
                  <Database size={15} />
                  <div>
                    <label htmlFor="capture">JOB CAPTURE</label>
                    <select
                      id="capture"
                      value={selected}
                      onChange={(e) => setSelected(e.target.value)}
                    >
                      {runs.map((r) => (
                        <option key={r.run_id} value={r.run_id}>
                          {r.run_id}
                          {r.mode === "replay" ? " · replay" : ""}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <div className="capture-divider" />
                <div className="capture-meta">
                  <span>{fullDate}</span>
                  <small>
                    Job {run.job_id} · {nodes.length} observed nodes
                  </small>
                </div>
                <div className="capture-toolbar">
                  <span className={`pill ${live ? "receiving" : ""}`}>
                    {live ? <Radio size={11} /> : <Clock3 size={11} />}{" "}
                    {live ? "Live view" : "Saved capture"}
                  </span>
                  <button
                    className={`icon-button ${loading ? "spinning" : ""}`}
                    title="Refresh telemetry"
                    aria-label="Refresh telemetry"
                    onClick={() => setRevision((r) => r + 1)}
                  >
                    <RefreshCw size={14} />
                  </button>
                </div>
              </div>
              <RunAlerts
                runId={selected}
                onInspect={(node, start, end) => {
                  setView("overview");
                  setNode(node);
                  zoom(start, end);
                }}
              />
              {view !== "jobs" && (
                <div className="filters">
                  <div className="filter-node">
                    <ListFilter size={14} />
                    <select
                      aria-label="Node filter"
                      value={node}
                      onChange={(e) => setNode(e.target.value)}
                    >
                      <option value="">All observed nodes</option>
                      {nodes.map((n) => (
                        <option key={n} value={n}>
                          {n}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="window-filter">
                    <button
                      className="button range-button"
                      onClick={() => setRangeOpen(!rangeOpen)}
                    >
                      <Clock3 size={13} />
                      {isCapture
                        ? "Capture window"
                        : live
                          ? "Last 5 minutes"
                          : `${range ? duration(range[1] - range[0]) : "Selected"} window`}
                      <ChevronRight size={12} />
                    </button>
                    {rangeOpen && (
                      <div className="range-popover">
                        <strong>Inspection window · UTC</strong>
                        <label>
                          Start
                          <input
                            aria-label="Window start UTC"
                            type="datetime-local"
                            step="0.001"
                            value={draft[0]}
                            onChange={(e) =>
                              setDraft([e.target.value, draft[1]])
                            }
                          />
                        </label>
                        <label>
                          End (exclusive)
                          <input
                            aria-label="Window end UTC"
                            type="datetime-local"
                            step="0.001"
                            value={draft[1]}
                            onChange={(e) =>
                              setDraft([draft[0], e.target.value])
                            }
                          />
                        </label>
                        <small>
                          Maximum 24 hours. All charts and calculations use this
                          same interval.
                        </small>
                        <button
                          className="button primary"
                          onClick={() => {
                            const a = Date.parse(draft[0] + "Z") / 1000,
                              b = Date.parse(draft[1] + "Z") / 1000;
                            if (
                              !Number.isFinite(a) ||
                              !Number.isFinite(b) ||
                              a < 0 ||
                              b - a < 0.001 ||
                              b - a > 86400
                            ) {
                              setError(
                                "Choose a valid UTC interval between 1 millisecond and 24 hours.",
                              );
                              return;
                            }
                            zoom(a, b);
                            setRangeOpen(false);
                          }}
                        >
                          Apply window
                        </button>
                      </div>
                    )}
                  </div>
                  {range && (
                    <span className="window-stamp">
                      {stamp(range[0]).slice(11)} — {stamp(range[1]).slice(11)}{" "}
                      UTC <span>· {duration(range[1] - range[0])}</span>
                    </span>
                  )}
                  {(!isCapture || node) && (
                    <button className="text-button" onClick={reset}>
                      Reset view
                    </button>
                  )}
                  <button
                    className={`live-button ${live ? "selected" : ""}`}
                    onClick={() => setLive(!live)}
                    disabled={run.mode === "replay"}
                    title={
                      run.mode === "replay"
                        ? "Historical replays cannot stream"
                        : "Live mode follows server time. Missing current data stays visible."
                    }
                  >
                    <Radio size={13} />
                    {live ? "Following live" : "Follow live"}
                  </button>
                </div>
              )}
              {view === "jobs" ? (
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Job captures</h2>
                      <p>
                        {runs.length} captures on this page. These are received
                        allocations, not the entire cluster inventory.
                      </p>
                    </div>
                    <div className="search">
                      <Search size={14} />
                      <input
                        aria-label="Search job captures"
                        placeholder="Find a job or capture"
                        value={search}
                        onChange={(e) => setSearch(e.target.value)}
                      />
                    </div>
                  </div>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          <th>CAPTURE / JOB</th>
                          <th>TYPE</th>
                          <th>OBSERVED GPUS</th>
                          <th>MEASUREMENTS</th>
                          <th>LAST MEASUREMENT · UTC</th>
                          <th />
                        </tr>
                      </thead>
                      <tbody>
                        {runs
                          .filter((r) =>
                            `${r.run_id} ${r.job_id}`
                              .toLowerCase()
                              .includes(search.toLowerCase()),
                          )
                          .map((r) => (
                            <tr key={r.run_id}>
                              <td>
                                <button
                                  className="row-title"
                                  onClick={() => choose(r.run_id)}
                                >
                                  {r.run_id}
                                </button>
                                <small>Job {r.job_id}</small>
                              </td>
                              <td>
                                <span className="pill">
                                  {r.mode === "replay"
                                    ? "Replay"
                                    : "Live-origin capture"}
                                </span>
                              </td>
                              <td>
                                {
                                  r.sources.filter((s) => s.gpu_index >= 0)
                                    .length
                                }
                              </td>
                              <td>{count(r.sample_count)}</td>
                              <td>
                                {r.last_measurement_at
                                  ? stamp(r.last_measurement_at)
                                  : "No samples"}
                              </td>
                              <td>
                                <button
                                  className="text-button"
                                  onClick={() => choose(r.run_id)}
                                >
                                  Investigate <ArrowRight size={12} />
                                </button>
                              </td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="panel-bottom">
                    <span>
                      Source freshness does not establish scheduler state or
                      workload health.
                    </span>
                    <div>
                      <button
                        className="icon-button"
                        aria-label="Newer captures"
                        disabled={cursors.length === 1}
                        onClick={() => setCursors((old) => old.slice(0, -1))}
                      >
                        <ChevronLeft size={14} />
                      </button>
                      <button
                        className="icon-button"
                        aria-label="Older captures"
                        disabled={!nextCursor}
                        onClick={() =>
                          setCursors((old) => [...old, nextCursor])
                        }
                      >
                        <ChevronRight size={14} />
                      </button>
                    </div>
                  </div>
                </section>
              ) : (
                <>
                  {!current && loading && !error && (
                    <div className="loading-state" role="status">
                      <RefreshCw size={18} /> Loading measurements and evidence…
                    </div>
                  )}
                  {current && (
                    <div
                      className={
                        loading ? "data-content updating" : "data-content"
                      }
                      aria-busy={loading}
                    >
                      {view === "overview" ? (
                        <>
                          <div className="kpi-grid">
                            <div className="kpi">
                              <span>
                                <Activity size={13} /> GPU activity{" "}
                                <Info text="Percent of the sampling period during which at least one GPU kernel was running. This is not SM occupancy, useful compute efficiency, or MFU." />
                              </span>
                              <strong>
                                {pct(current.gpu_mean)}
                                <em>%</em>
                              </strong>
                              <small>
                                Across {count(current.gpu_count)} valid
                                observations
                              </small>
                            </div>
                            <div className="kpi">
                              <span>
                                <Clock3 size={13} /> Low-activity observations{" "}
                                <Info text="Share of valid samples below 10% GPU activity. Startup and shutdown count too. This is not the fraction of wasted GPU hours." />
                              </span>
                              <strong>
                                {pct(current.low_pct)}
                                <em>%</em>
                              </strong>
                              <small>
                                Below 10% activity · includes start / stop
                              </small>
                            </div>
                            <div className="kpi">
                              <span>
                                <SlidersHorizontal size={13} /> Peak peer spread{" "}
                                <Info text="Largest difference between peer GPU bucket means, comparing the same time bucket with at least two valid samples per GPU. Not proof of a slow rank." />
                              </span>
                              <strong>
                                {pct(current.peer_spread.max_pp)}
                                <em>pp</em>
                              </strong>
                              <small>
                                {current.peer_spread.paired_buckets
                                  ? `${current.peer_spread.divergent_buckets} of ${current.peer_spread.paired_buckets} bins ≥25 pp`
                                  : "Need at least two measured peers"}
                              </small>
                            </div>
                            <div className="kpi">
                              <span>
                                <Cpu size={13} /> Observed GPUs
                              </span>
                              <strong>
                                {observedGPUs}
                                <em>/ {expectedGPUs}</em>
                              </strong>
                              <small>
                                In this window ·{" "}
                                {current.samples.toLocaleString()} samples
                              </small>
                            </div>
                          </div>
                          <div className="context-strip">
                            <span>
                              <span
                                className={`status-dot ${run.data_status === "fresh" ? "green" : ""}`}
                              />
                              {run.data_status === "fresh"
                                ? "Recent telemetry"
                                : "No recent telemetry"}{" "}
                              <b>·</b> Last measurement{" "}
                              {age(run.last_measurement_at)}
                            </span>
                            <button
                              className="coverage-link"
                              onClick={() => setView("coverage")}
                            >
                              <span
                                className={`status-dot ${current.training?.valid_count ? "green" : "amber"}`}
                              />
                              {current.training?.valid_count
                                ? "Completed-step evidence available"
                                : "Training impact not yet measurable"}
                              <ArrowUpRight size={11} />
                            </button>
                          </div>
                          {current.missing_sources.length > 0 && (
                            <div className="notice">
                              <TriangleAlert size={15} />
                              <span>
                                No measurements in this window for{" "}
                                {current.missing_sources.join(", ")}. Missing
                                data is not zero activity.
                              </span>
                            </div>
                          )}
                          {!current.samples &&
                          !current.training?.event_count ? (
                            <div className="empty-state">
                              <Clock3 />
                              <h2>No measurements in this interval</h2>
                              <p>
                                The capture still contains{" "}
                                {count(run.sample_count)} measurements. Return
                                to its recorded window or choose another
                                interval.
                              </p>
                              <button
                                className="button primary"
                                onClick={reset}
                              >
                                Return to capture window
                              </button>
                            </div>
                          ) : (
                            <>
                              <HealthPanel
                                data={health.data}
                                error={health.error}
                                onSelect={(value, a, b) => {
                                  setNode(value);
                                  zoom(a, b);
                                }}
                              />
                              <div className="investigation-grid">
                                <Timeline
                                  data={current}
                                  detections={health.data?.detections}
                                  metric="gpu"
                                  title="Are the GPUs working together?"
                                  subtitle="GPU kernel activity · same timestamps across all peers"
                                  unit="%"
                                  onZoom={zoom}
                                  brush
                                />
                                <section className="panel findings-panel">
                                  <div className="panel-heading">
                                    <div>
                                      <h2>What deserves a closer look</h2>
                                      <p>
                                        Observed signals, with the evidence
                                        attached.
                                      </p>
                                    </div>
                                    <span className="count-badge">
                                      {current.findings.length}
                                    </span>
                                  </div>
                                  <div className="findings-list">
                                    {current.findings.map((item, index) => (
                                      <button
                                        className={`finding ${item.kind === "measurement_gap" ? "gap" : ""}`}
                                        key={item.id}
                                        onClick={() => setFinding(item)}
                                      >
                                        <span className="finding-icon">
                                          {item.kind === "measurement_gap" ? (
                                            <Settings2 size={14} />
                                          ) : (
                                            <Activity size={14} />
                                          )}
                                        </span>
                                        <div>
                                          <span className="finding-label">
                                            {item.kind === "measurement_gap"
                                              ? "MEASUREMENT GAP"
                                              : `OBSERVATION ${String(index + 1).padStart(2, "0")}`}
                                          </span>
                                          <h3>{item.title}</h3>
                                          <p>{item.detail}</p>
                                          <span className="finding-action">
                                            View evidence & checks{" "}
                                            <ArrowRight size={12} />
                                          </span>
                                        </div>
                                      </button>
                                    ))}
                                  </div>
                                  <div className="findings-footer">
                                    <Shield size={12} /> Deterministic
                                    observations · no root-cause claim
                                  </div>
                                </section>
                              </div>
                              <IncidentPanel
                                runId={selected}
                                start={current.start}
                                end={current.end}
                                node={node}
                                revision={revision}
                                onSelect={(value, a, b) => {
                                  setNode(value);
                                  zoom(a, b);
                                }}
                              />
                              <PredictionsPanel
                                revision={revision}
                                runId={selected}
                                start={current.start}
                                end={current.end}
                                node={node}
                              />
                              <TrainingPanel
                                detections={health.data?.detections}
                                data={current.training}
                                start={current.start}
                                end={current.end}
                                onZoom={zoom}
                              />
                              <ActivityMap
                                data={current}
                                onSelect={(value, a, b) => {
                                  setNode(value);
                                  zoom(a, b);
                                }}
                              />
                              <section className="panel">
                                <div className="panel-heading">
                                  <div>
                                    <h2>Which node behaves differently?</h2>
                                    <p>
                                      Sample-weighted values for this window.
                                      Select a node to isolate its signals.
                                    </p>
                                  </div>
                                  <span className="pill">
                                    {nodes.length} observed nodes in capture
                                  </span>
                                </div>
                                <div className="table-scroll">
                                  <table className="node-table">
                                    <thead>
                                      <tr>
                                        <th>NODE / GPU</th>
                                        <th>GPU ACTIVITY · MEAN</th>
                                        <th>LOW-ACTIVITY SAMPLES</th>
                                        <th>PEAK MEMORY</th>
                                        <th>TX PACKETS / S</th>
                                        <th />
                                      </tr>
                                    </thead>
                                    <tbody>
                                      {current.sources.map((s) => (
                                        <tr key={sourceName(s)}>
                                          <td>
                                            <button
                                              className="row-title"
                                              onClick={() => setNode(s.node_id)}
                                            >
                                              <Server
                                                size={13}
                                                style={{
                                                  color: sourceColor(s),
                                                }}
                                              />
                                              {s.node_id}
                                            </button>
                                            <small>
                                              GPU {s.gpu_index} ·{" "}
                                              {count(s.samples)} samples
                                            </small>
                                            <small>
                                              {s.gpu_models.length
                                                ? s.gpu_models.join(" / ")
                                                : "Model not recorded"}
                                            </small>
                                          </td>
                                          <td>
                                            <span className="metric-bar">
                                              <i
                                                style={{
                                                  width: `${s.gpu_mean ?? 0}%`,
                                                  background: sourceColor(s),
                                                }}
                                              />
                                            </span>
                                            <strong className="table-number">
                                              {pct(s.gpu_mean)}%
                                            </strong>
                                            <small>P95 {pct(s.gpu_p95)}%</small>
                                          </td>
                                          <td>
                                            <strong>
                                              {s.gpu_count
                                                ? pct(
                                                    (s.low_count /
                                                      s.gpu_count) *
                                                      100,
                                                  )
                                                : "—"}
                                              %
                                            </strong>
                                            <small>
                                              {count(s.low_count)} observations
                                              below 10%
                                            </small>
                                          </td>
                                          <td>
                                            {s.memory_peak_mib === null
                                              ? "—"
                                              : `${(s.memory_peak_mib / 1024).toFixed(2)} GiB`}
                                            <small>{memoryCapacity(s)}</small>
                                            {s.memory_peak_pct != null && (
                                              <small>
                                                {s.memory_peak_pct.toFixed(1)}%
                                                peak of matched memory ratios
                                              </small>
                                            )}
                                          </td>
                                          <td>
                                            {numeric(s.packets_mean)}
                                            <small>
                                              Observed port rate · may be shared
                                            </small>
                                          </td>
                                          <td>
                                            <button
                                              className="icon-button"
                                              aria-label={`Inspect ${s.node_id}`}
                                              onClick={() => setNode(s.node_id)}
                                            >
                                              <ArrowUpRight size={14} />
                                            </button>
                                          </td>
                                        </tr>
                                      ))}
                                    </tbody>
                                  </table>
                                </div>
                              </section>
                              <div className="network-heading">
                                <div>
                                  <h2>Does the network activity line up?</h2>
                                  <p>
                                    Use the shared timestamps to compare traffic
                                    and waiting with GPU behavior. Port counters
                                    alone do not prove a network bottleneck.
                                  </p>
                                </div>
                                <span className="pill">
                                  <Network size={11} /> Node-port observations
                                </span>
                              </div>
                              <div className="network-grid">
                                <Timeline
                                  data={current}
                                  detections={health.data?.detections}
                                  metric="packets"
                                  title="Transmit packet rate"
                                  subtitle="Counter delta ÷ actual polling interval · one channel per node"
                                  unit="packets/s"
                                  network
                                  onZoom={zoom}
                                />
                                <Timeline
                                  data={current}
                                  detections={health.data?.detections}
                                  metric="wait"
                                  title="Transmit-wait activity"
                                  subtitle="Native wait ticks ÷ actual polling interval · not a percentage"
                                  unit="ticks/s"
                                  network
                                  onZoom={zoom}
                                />
                              </div>
                            </>
                          )}
                        </>
                      ) : (
                        <>
                          <Inventory sources={current.sources} />
                          <section className="panel">
                            <div className="panel-heading">
                              <div>
                                <h2>What this capture can support</h2>
                                <p>
                                  Availability is evaluated independently per
                                  signal. A missing training metric does not
                                  invalidate a measured GPU sample.
                                </p>
                              </div>
                              <span className="pill">
                                {count(current.samples)} samples in selected
                                window
                              </span>
                            </div>
                            <div className="coverage-list">
                              {coverages.map((item) => (
                                <div className="coverage-row" key={item.name}>
                                  <span
                                    className={`coverage-status ${item.count ? "available" : "missing"}`}
                                  >
                                    {item.count ? (
                                      <Check size={15} />
                                    ) : (
                                      <Settings2 size={15} />
                                    )}
                                  </span>
                                  <div>
                                    <h3>{item.name}</h3>
                                    <p>{item.detail}</p>
                                    <small>{item.action}</small>
                                  </div>
                                  <div className="coverage-value">
                                    <strong>
                                      {item.completedSteps
                                        ? `${count(item.count)} steps`
                                        : current.samples
                                          ? `${((item.count / current.samples) * 100).toFixed(1)}%`
                                          : "—"}
                                    </strong>
                                    <small>
                                      {count(item.count)}{" "}
                                      {item.completedSteps
                                        ? "distinct eligible step events"
                                        : "eligible observations"}
                                    </small>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </section>
                          <div className="coverage-grid">
                            {[
                              {
                                title: "Capacity & efficiency",
                                icon: Cpu,
                                items: [
                                  "Scheduler allocation requests and resource ownership",
                                  "SM activity, tensor activity, power and thermal limits",
                                  "Scheduler ownership and a declared pricing model",
                                ],
                                reason:
                                  "Required before reporting saturation, useful-compute efficiency, or dollar savings.",
                              },
                              {
                                title: "Training diagnosis",
                                icon: Activity,
                                items: [
                                  "Completed-step duration with completion timestamp per rank",
                                  "NCCL / collective timing and input pipeline timing",
                                  "Job lifecycle events and configuration changes",
                                ],
                                reason:
                                  "Required to distinguish compute, communication and input waiting, and to identify a slow rank.",
                              },
                              {
                                title: "Fabric diagnosis",
                                icon: Network,
                                items: [
                                  "NIC / port identity, link speed and counter-unit provenance",
                                  "Topology and switch queue / congestion telemetry",
                                  "Per-job attribution on shared nodes and ports",
                                ],
                                reason:
                                  "Required before claiming a saturated link, a failing hop, or a network root cause.",
                              },
                            ].map((item) => (
                              <section
                                className="panel instrumentation-card"
                                key={item.title}
                              >
                                <item.icon size={19} />
                                <h2>{item.title}</h2>
                                <span className="pill">
                                  Additional instrumentation needed
                                </span>
                                <ul>
                                  {item.items.map((text) => (
                                    <li key={text}>{text}</li>
                                  ))}
                                </ul>
                                <p>{item.reason}</p>
                              </section>
                            ))}
                          </div>
                          <section className="panel method-panel">
                            <h2>How the current observations are calculated</h2>
                            <p>
                              GPU activity is the mean of valid telemetry
                              observations. Low activity means a sample below
                              10%. Peer spread compares aligned bucket means
                              with at least two valid samples per GPU, and
                              surfaces spreads ≥25 percentage points when a peer
                              is ≥50% active. These inspection thresholds are
                              transparent rules, not a validated anomaly
                              detector.
                            </p>
                            <p>
                              Packet and wait rates use each observation’s
                              actual polling interval. Invalid or flagged values
                              are excluded independently per metric; legacy step
                              timings without causal observation timestamps are
                              excluded. Port counters are never summed across
                              GPU channels. The console does not infer scheduler
                              completion or classify a workload as healthy from
                              missing data.
                            </p>
                            <small>
                              Method: {current.method_version} · Snapshot{" "}
                              {current.snapshot} · All metrics reflect the
                              selected window.
                            </small>
                          </section>
                        </>
                      )}
                    </div>
                  )}
                </>
              )}
              <footer className="content-footer">
                <span>
                  <Shield size={11} /> Observed allocation, not whole-cluster
                  inventory
                </span>
                <span>
                  Read-only investigation · Original measurement time preserved
                  {serverTime
                    ? ` · API ${new Date(serverTime * 1000).toISOString().slice(11, 19)} UTC`
                    : ""}
                </span>
              </footer>
            </>
          )}
        </div>
      </main>
      {finding && (
        <>
          <button
            className="drawer-overlay"
            aria-label="Close evidence details"
            onClick={() => setFinding(null)}
          />
          <aside
            ref={drawerRef}
            tabIndex={-1}
            className="evidence-drawer"
            role="dialog"
            aria-modal="true"
            aria-labelledby="evidence-title"
          >
            <div className="drawer-top">
              <span>
                <FileText size={14} /> INVESTIGATION EVIDENCE
              </span>
              <button
                className="icon-button"
                aria-label="Close evidence"
                onClick={() => setFinding(null)}
              >
                <X size={18} />
              </button>
            </div>
            <span
              className={`pill ${finding.kind === "measurement_gap" ? "gap-pill" : ""}`}
            >
              {finding.kind === "measurement_gap"
                ? "Measurement gap"
                : "Observed signal"}
            </span>
            <h2 id="evidence-title">{finding.title}</h2>
            <p>{finding.detail}</p>
            <h3>What was measured</h3>
            {finding.evidence.map((text) => (
              <div className="evidence-fact" key={text}>
                <Check size={14} />
                <span>{text}</span>
              </div>
            ))}
            {finding.start !== null && finding.end !== null && (
              <button
                className="button primary"
                onClick={() => {
                  zoom(finding.start!, finding.end!);
                  setFinding(null);
                }}
              >
                Inspect {duration(finding.end - finding.start)} evidence
                interval <ArrowRight size={13} />
              </button>
            )}
            <h3>Suggested checks</h3>
            <ol>
              {finding.next_steps.map((text) => (
                <li key={text}>{text}</li>
              ))}
            </ol>
            <div className="drawer-limit">
              <Shield size={16} />
              <p>
                These checks are guidance based on the available signals. A root
                cause has not been established, and no remediation is executed.
              </p>
            </div>
            <small className="drawer-method">
              {current?.method_version} · selected window · snapshot{" "}
              {current?.snapshot}
            </small>
          </aside>
        </>
      )}
    </div>
  );
}

function Info({ text }: { text: string }) {
  return (
    <span className="info" title={text} aria-label={text}>
      i
    </span>
  );
}
