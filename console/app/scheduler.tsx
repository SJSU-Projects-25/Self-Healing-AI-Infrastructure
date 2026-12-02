"use client";

import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ClusterSource, SchedulerNode, SchedulerView } from "../lib/types";
import { clock } from "./charts";
import { healthNames } from "./health";

const number = (v: number | null | undefined) =>
  v == null ? "—" : v.toLocaleString("en", { maximumFractionDigits: 2 });
const stamp = (v: number | null | undefined) =>
  v == null
    ? "unknown"
    : new Date(v * 1000).toISOString().replace("T", " ").slice(0, 19) + " UTC";
const offline = (n: SchedulerNode) =>
  n.states.some((s) => ["DOWN", "NOT_RESPONDING", "UNKNOWN"].includes(s));
const nodeState = (n: SchedulerNode) =>
  offline(n)
    ? "unavailable"
    : n.states.includes("DRAIN")
      ? "drained"
      : n.states.includes("ALLOCATED")
        ? "allocated"
        : n.states.includes("MIXED")
          ? "mixed"
          : n.states.includes("IDLE")
            ? "idle"
            : "unknown";

function CapacityChart({
  view,
  kind,
  title,
}: {
  view: SchedulerView;
  kind: "allocated_gpus" | "down_nodes";
  title: string;
}) {
  const rows = useMemo(() => {
    const points = new Map(
      view.history.map((p) => [p.timestamp, p.metrics[kind]?.mean ?? null]),
    );
    const first = Math.floor((view.server_time - 86400) / 300) * 300;
    return Array.from({ length: 289 }, (_, i) => ({
      timestamp: first + i * 300,
      value: points.get(first + i * 300) ?? null,
    }));
  }, [view.history, view.server_time, kind]);
  const color = kind === "down_nodes" ? "#c9617b" : "#5779dd";
  return (
    <section className="scheduler-trend">
      <h3>{title}</h3>
      <p>Last 24 hours · five-minute means · gaps are unknown</p>
      <div>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={rows}
            margin={{ top: 5, right: 18, left: 0, bottom: 0 }}
          >
            <CartesianGrid
              stroke="#e7edf5"
              strokeDasharray="3 3"
              vertical={false}
            />
            <XAxis
              dataKey="timestamp"
              type="number"
              domain={[rows[0].timestamp, rows.at(-1)!.timestamp]}
              tickFormatter={clock}
              minTickGap={60}
            />
            <YAxis allowDecimals={false} width={35} domain={[0, "auto"]} />
            <Tooltip labelFormatter={(v) => stamp(Number(v))} />
            <Line
              name={title}
              dataKey="value"
              stroke={color}
              strokeWidth={1.8}
              dot={{ r: 2, fill: color, strokeWidth: 0 }}
              connectNulls={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}

export function SchedulerPanel({
  sources,
  serverTime,
}: {
  sources: ClusterSource[];
  serverTime: number;
}) {
  const [view, setView] = useState<SchedulerView | null>(null),
    [error, setError] = useState("");
  const [search, setSearch] = useState(""),
    [partition, setPartition] = useState(""),
    [state, setState] = useState("");
  useEffect(() => {
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const response = await fetch("/api/scheduler", {
          signal: abort.signal,
          cache: "no-store",
        });
        if (!response.ok)
          throw new Error(
            "Scheduler inventory is unavailable. Retrying in the background.",
          );
        const result: SchedulerView = await response.json();
        if (!abort.signal.aborted) {
          setView(result);
          setError("");
        }
      } catch (e) {
        if (!abort.signal.aborted) setError((e as Error).message);
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(load, 15000);
      }
    };
    load();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, []);
  const nodes = view?.snapshot?.nodes || [];
  const partitions = [...new Set(nodes.flatMap((n) => n.partitions))].sort();
  const selected = nodes.filter(
    (n) =>
      (!partition || n.partitions.includes(partition)) &&
      (!state ||
        (state === "gpu" ? !!n.configured_gpus : nodeState(n) === state)) &&
      (!search ||
        `${n.node_id} ${n.gpu_resources || ""} ${n.reason || ""}`
          .toLowerCase()
          .includes(search.toLowerCase())),
  );
  const fresh = view?.status === "fresh" && !error;
  const total = (
    key:
      | "configured_gpus"
      | "allocated_gpus"
      | "configured_cpus"
      | "allocated_cpus",
  ) =>
    selected.some((n) => n[key] === null)
      ? null
      : selected.reduce((sum, n) => sum + (n[key] ?? 0), 0);
  const reporting = (node: SchedulerNode) =>
    sources.filter(
      (s) =>
        s.reporting &&
        s.gpu_index >= 0 &&
        node.aliases.includes(s.node_id) &&
        s.last_at !== null &&
        serverTime - s.last_at >= -5 &&
        serverTime - s.last_at <= 15,
    );
  const covered = selected.filter((n) => reporting(n).length > 0).length;
  return (
    <section
      className="panel scheduler-panel"
      aria-label="Cluster scheduler inventory"
    >
      <div className="panel-heading">
        <div>
          <span className="workspace-eyebrow">
            CLUSTER-WIDE · SLURM REPORTS
          </span>
          <h2>All-node overview</h2>
          <p>
            Visible scheduler inventory and allocations · separate from GPU
            activity and model health
          </p>
        </div>
        <span className={`status-tag ${fresh ? "live" : ""}`}>
          {error ? "connection unavailable" : view?.status || "connecting"}
        </span>
      </div>
      {error && (
        <p role="alert" className="retention-notice">
          {error} {view?.snapshot && "Showing the last received inventory."}
        </p>
      )}
      {view?.status === "missing" && (
        <p className="scheduler-note">
          The scheduler feed has not reported yet. No cluster inventory is
          assumed.
        </p>
      )}
      {view?.snapshot && (
        <>
          <p className="scheduler-note">
            Polled {stamp(view.snapshot.observed_at)} · collector interval 60s ·
            underlying node measurement age is unknown.
            {!fresh &&
              " Scheduler data is stale or unavailable; current measurements are withheld."}
            {view.snapshot.dropped_snapshots > 0 &&
              ` Collector reports ${view.snapshot.dropped_snapshots} expired/evicted snapshots.`}
          </p>
          <div className="scheduler-toolbar">
            <label>
              Find node
              <input
                aria-label="Find scheduler node"
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Node, GPU type or reason"
              />
            </label>
            <label>
              Partition
              <select
                aria-label="Scheduler partition"
                value={partition}
                onChange={(e) => setPartition(e.target.value)}
              >
                <option value="">All visible partitions</option>
                {partitions.map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            <label>
              Show
              <select
                aria-label="Scheduler state"
                value={state}
                onChange={(e) => setState(e.target.value)}
              >
                <option value="">All visible nodes</option>
                <option value="gpu">GPU nodes</option>
                <option value="unavailable">Unavailable</option>
                <option value="drained">Drained</option>
                <option value="idle">Idle</option>
                <option value="mixed">Mixed</option>
                <option value="allocated">Allocated</option>
              </select>
            </label>
            <span>
              {selected.length} of {nodes.length} nodes
            </span>
          </div>
          <div className="scheduler-stats">
            {[
              ["Visible nodes", selected.length],
              ["Configured GPUs", total("configured_gpus")],
              ["Allocated GPUs", total("allocated_gpus")],
              ["Unavailable nodes", selected.filter(offline).length],
              ["Detailed collector nodes", covered],
            ].map(([label, value]) => (
              <div key={label}>
                <span>{label}</span>
                <strong>{number(value as number | null)}</strong>
              </div>
            ))}
          </div>
          <div
            className="scheduler-status-grid"
            aria-label="Scheduler node map"
          >
            {selected.map((n) => (
              <button
                key={n.node_id}
                className={`scheduler-node ${nodeState(n)} ${!fresh ? "stale" : ""}`}
                onClick={() => setSearch(n.node_id)}
                title={`${n.node_id} · ${n.states.join(" + ")} · ${n.gpu_resources || "CPU node"}${n.reason ? ` · ${n.reason}` : ""}`}
              >
                <b>{n.node_id}</b>
                <small>{n.states.join(" + ").replaceAll("_", " ")}</small>
                <span>
                  {n.configured_gpus
                    ? `${number(n.allocated_gpus)}/${n.configured_gpus} GPU allocated`
                    : "CPU node"}
                </span>
              </button>
            ))}
          </div>
          <p className="scheduler-note">
            State colors describe Slurm availability. Allocated GPUs are
            reserved, not necessarily busy. Read access does not grant
            allocation access to every partition.
          </p>
          <details className="scheduler-details">
            <summary>
              Node resources & detailed-collector coverage ({selected.length})
            </summary>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Node / partitions</th>
                    <th>Scheduler state</th>
                    <th>GPU allocation</th>
                    <th>CPU allocation</th>
                    <th>Reported load</th>
                    <th>Reported free RAM</th>
                    <th>GPU measurements / ML</th>
                    <th>Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {selected.map((n) => {
                    const detail = reporting(n);
                    return (
                      <tr key={n.node_id}>
                        <td>
                          <b>{n.node_id}</b>
                          <small>{n.partitions.join(", ")}</small>
                        </td>
                        <td>{n.states.join(" + ")}</td>
                        <td>
                          {number(n.allocated_gpus)} /{" "}
                          {number(n.configured_gpus)}
                          <small>{n.gpu_resources || "No GPU resources"}</small>
                        </td>
                        <td>
                          {number(n.allocated_cpus)} /{" "}
                          {number(n.configured_cpus)}
                        </td>
                        <td>
                          {fresh && !offline(n)
                            ? number(n.reported_cpu_load)
                            : "—"}
                        </td>
                        <td>
                          {fresh && !offline(n)
                            ? `${number(n.reported_free_memory_mb)} MB`
                            : "—"}
                          <small>Slurm free memory · not memory pressure</small>
                        </td>
                        <td>
                          {detail.length
                            ? detail.map((s) => (
                                <a
                                  key={`${s.run_id}/${s.gpu_index}`}
                                  href={`/?run=${encodeURIComponent(s.run_id)}&view=overview`}
                                >
                                  {number(s.gpu_util_pct)}% activity ·{" "}
                                  {s.prediction?.status === "predicted" &&
                                  serverTime - s.prediction.measured_at >= -1 &&
                                  serverTime - s.prediction.measured_at <= 15
                                    ? healthNames[
                                        s.prediction.predicted_state || ""
                                      ] || s.prediction.predicted_state
                                    : "Model unavailable"}
                                </a>
                              ))
                            : "No detailed collector · model not evaluated"}
                        </td>
                        <td>{n.reason || "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </details>
          <div className="scheduler-queue">
            <span>Cluster queue · unfiltered: </span>
            {view.snapshot.jobs ? (
              Object.entries(view.snapshot.jobs).map(([s, count]) => (
                <span key={s}>
                  {s.replaceAll("_", " ")}: <b>{count}</b>{" "}
                </span>
              ))
            ) : (
              <span>Queue unavailable</span>
            )}
            {!!Object.keys(view.snapshot.pending_reasons || {}).length && (
              <p>
                Pending:{" "}
                {Object.entries(view.snapshot.pending_reasons || {})
                  .map(([reason, count]) => `${reason}: ${count}`)
                  .join(" · ")}
              </p>
            )}
          </div>
          <details className="scheduler-details">
            <summary>
              Cluster allocation & availability trends · unfiltered
            </summary>
            <div className="scheduler-trends">
              <CapacityChart
                view={view}
                kind="allocated_gpus"
                title="Allocated GPUs"
              />
              <CapacityChart
                view={view}
                kind="down_nodes"
                title="Unavailable nodes"
              />
            </div>
          </details>
        </>
      )}
    </section>
  );
}
