"use client";

import { useEffect, useState } from "react";
import { TriangleAlert, ArrowUpRight } from "lucide-react";
import type { HealthView } from "../lib/types";
import { clock, sourceKey, sourceName } from "./charts";

export const healthNames: Record<string, string> = {
  healthy: "Healthy",
  ib_contention: "IB contention",
  allreduce_pause: "AllReduce pause",
  warming_up: "Warming up",
  unavailable: "Unavailable",
  unsupported: "Unsupported",
  late_data: "Late data",
  unknown: "No predictions / gap",
};
export const healthColors: Record<string, string> = {
  healthy: "#328576",
  ib_contention: "#cf5548",
  allreduce_pause: "#b57b15",
  warming_up: "#8e9db8",
  unavailable: "#c6cedb",
  unsupported: "#c6cedb",
  late_data: "#c6cedb",
  unknown: "#e9edf3",
};
export function useHealth(
  runId: string,
  start: number | undefined,
  end: number | undefined,
  node: string,
  revision: number,
) {
  const [result, setResult] = useState<{
    scope: string;
    data: HealthView | null;
    error: string;
  }>({ scope: "", data: null, error: "" });
  const scope = `${runId}|${start}|${end}|${node}`;
  useEffect(() => {
    if (!runId || start === undefined || end === undefined) return;
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      try {
        const query = new URLSearchParams({
          start: String(start),
          end: String(end),
        });
        if (node) query.set("node_id", node);
        const response = await fetch(
          `/api/runs/${encodeURIComponent(runId)}/health?${query}`,
          { signal: abort.signal, cache: "no-store" },
        );
        const body = await response.json();
        if (!response.ok)
          throw new Error(body.error || "Model health is unavailable.");
        if (!abort.signal.aborted) setResult({ scope, data: body, error: "" });
      } catch (error) {
        if (!abort.signal.aborted)
          setResult({
            scope,
            data: null,
            error:
              error instanceof Error
                ? error.message
                : "Model health is unavailable.",
          });
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(refresh, 5000);
      }
    };
    refresh();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [runId, start, end, node, scope, revision]);
  return result.scope === scope ? result : { data: null, error: "" };
}

export function HealthPanel({
  data,
  error,
  onSelect,
}: {
  data: HealthView | null;
  error: string;
  onSelect: (node: string, start: number, end: number) => void;
}) {
  if (!data)
    return (
      <section className="panel health-panel">
        <h2>Model health & detections</h2>
        <p role="status">
          {error
            ? `${error} Retrying. Health is unknown.`
            : "Loading model health…"}
        </p>
      </section>
    );
  const recorded = data.mode === "replay" || data.server_time - data.end > 30;
  const counts: Record<string, number> = {};
  const cells = new Map<string, Record<string, number>>();
  for (const bucket of data.buckets) {
    cells.set(`${sourceKey(bucket)}:${bucket.index}`, bucket.states);
    for (const [state, count] of Object.entries(bucket.states))
      counts[state] = (counts[state] || 0) + count;
  }
  const abnormal = (counts.ib_contention || 0) + (counts.allreduce_pause || 0);
  return (
    <section
      className="panel health-panel"
      aria-label="Model health and detections"
    >
      <div className="panel-heading">
        <div>
          <h2>Model health & detections</h2>
          <p>
            {recorded
              ? "Recorded evidence · not a current cluster alert"
              : "Recent evidence · experimental model"}
          </p>
        </div>
        <span className="pill">
          Experimental · {recorded ? "Recorded" : "Recent"}
        </span>
      </div>
      <div
        className={`health-notice ${abnormal ? "abnormal" : ""}`}
        role={
          data.detections.some((d) => d.recovery === "ongoing") && !recorded
            ? "alert"
            : "status"
        }
      >
        <TriangleAlert size={20} />
        <div>
          <strong>
            {abnormal
              ? `${counts.ib_contention || 0} IB contention · ${counts.allreduce_pause || 0} AllReduce pause observations`
              : !counts.healthy
                ? "Health is unknown — no eligible model outputs"
                : "No abnormal model observations in this window"}
          </strong>
          <p>
            {data.detection_count} sustained source detection
            {data.detection_count === 1 ? "" : "s"} · {counts.healthy || 0}{" "}
            healthy observations. Unclassified and missing measurements do not
            establish health.
          </p>
        </div>
      </div>
      {abnormal > 0 && (
        <p className="health-explanation">
          <strong>What to check:</strong> compare the highlighted node’s
          transmit-wait and packet rate with its peers, then check
          completed-step duration for training impact. A model classification
          alone does not confirm the cause.
        </p>
      )}
      <div className="health-legend">
        {[
          "healthy",
          "ib_contention",
          "allreduce_pause",
          "warming_up",
          "unavailable",
          "unknown",
        ].map((state) => (
          <span key={state}>
            <i style={{ background: healthColors[state] }} />
            {healthNames[state]}
          </span>
        ))}
      </div>
      <div className="table-scroll">
        <div className="health-tracks">
          {data.sources.map((source) => (
            <div className="health-track" key={sourceKey(source)}>
              <span>{sourceName(source)}</span>
              <div
                className="health-cells"
                style={{
                  gridTemplateColumns: `repeat(${data.bucket_count}, minmax(1px, 1fr))`,
                }}
              >
                {Array.from({ length: data.bucket_count }, (_, index) => {
                  const states =
                    cells.get(`${sourceKey(source)}:${index}`) || {};
                  const state =
                    [
                      "ib_contention",
                      "allreduce_pause",
                      "unavailable",
                      "unsupported",
                      "late_data",
                      "warming_up",
                      "healthy",
                    ].find((s) => states[s]) || "unknown";
                  const start = data.start + index * data.bucket_seconds;
                  const end = Math.min(data.end, start + data.bucket_seconds);
                  const label = `${sourceName(source)} · ${clock(start)}–${clock(end)} UTC · ${
                    Object.entries(states)
                      .map(([s, n]) => `${n} ${healthNames[s] || s}`)
                      .join(", ") || "No predictions / gap"
                  }`;
                  return (
                    <button
                      key={index}
                      className={`health-cell ${state === "unknown" ? "unknown" : ""}`}
                      style={{ backgroundColor: healthColors[state] }}
                      aria-label={label}
                      title={label}
                      onClick={() =>
                        onSelect(
                          source.node_id,
                          Math.max(data.start, start - 5),
                          Math.min(data.end, end + 5),
                        )
                      }
                    />
                  );
                })}
              </div>
            </div>
          ))}
          <div className="health-axis">
            <span>{clock(data.start)}</span>
            <span>{clock(data.end)} UTC</span>
          </div>
        </div>
      </div>
      <p className="health-explanation">
        Each cell summarizes {data.bucket_seconds.toFixed(1)}s of observations;
        abnormal states take priority in mixed cells. Color shows presence, not
        continuous duration. Click a cell to inspect that node and interval.
      </p>
      <div className="detection-heading">
        <h3>Sustained model detections</h3>
        <span>≥5s contiguous evidence per node / GPU</span>
      </div>
      {!data.detections.length ? (
        <p className="health-explanation">
          {data.model_version
            ? "No sustained detection meets the rule in this selected window. Short abnormal bursts remain visible above."
            : "Waiting for a verified serving model. No health conclusion is available."}
        </p>
      ) : (
        <div className="detection-list">
          {data.detections.map((item) => (
            <button
              className={`detection-card ${item.state}`}
              key={item.id}
              onClick={() =>
                onSelect(
                  item.node_id,
                  Math.max(data.start, item.first_at - 10),
                  Math.min(data.end, (item.recovered_at ?? item.last_at) + 10),
                )
              }
            >
              <span className="detection-icon">
                <TriangleAlert size={18} />
              </span>
              <div>
                <strong>{healthNames[item.state]}</strong>
                <span>
                  {sourceName(item)} · {clock(item.first_at)}–
                  {clock(item.last_at)} UTC
                </span>
                <small>
                  {(item.last_at - item.first_at).toFixed(1)}s observed ·{" "}
                  {item.observations} classifications
                  {item.step_sources.includes("legacy_replay_proxy")
                    ? " · legacy replay step proxy"
                    : ""}
                </small>
              </div>
              <div className="detection-state">
                <b>
                  {item.recovery === "observed"
                    ? "Recovery observed"
                    : item.recovery === "ongoing" && !recorded
                      ? "Ongoing evidence"
                      : "Recovery not observed"}
                </b>
                <small>
                  {item.recovered_at
                    ? `Healthy from ${clock(item.recovered_at)} UTC`
                    : "Within selected window"}
                </small>
                <span>
                  Inspect evidence <ArrowUpRight size={13} />
                </span>
              </div>
            </button>
          ))}
        </div>
      )}
      {data.detections_truncated && (
        <p>
          Showing the latest 100 of {data.detection_count} detections. Narrow
          the node or time filter.
        </p>
      )}
      <p className="training-footnote">
        Window-scoped evidence, model {data.model_version || "not registered"}.
        Abnormal and recovery segments each require ≥5s of consecutive model
        outputs with gaps ≤1.5s, within one collector session. Shading on the
        charts marks sustained abnormal periods across the selected sources; it
        does not prove a cause or training impact. Persistent incidents and
        browser alerts are shown separately. Automated actions remain disabled.
      </p>
    </section>
  );
}
