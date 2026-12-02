"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Detection, TrainingProgress, TrainingSource } from "../lib/types";
import { clock, sourceColor } from "./charts";

const key = (source: TrainingSource) =>
  `${source.training_session_id}:${source.rank}`;
const label = (source: TrainingSource) =>
  `${source.node_id.split(".")[0]} · rank ${source.rank} · ${source.training_session_id}`;
const color = (source: TrainingSource) =>
  sourceColor({
    node_id: source.training_session_id + source.node_id,
    gpu_index: source.rank,
  });
const numeric = (value: number | null) =>
  value == null
    ? "—"
    : value.toLocaleString(undefined, { maximumFractionDigits: 1 });

export function TrainingPanel({
  data,
  start,
  end,
  onZoom,
  detections = [],
}: {
  data?: TrainingProgress | null;
  start: number;
  end: number;
  onZoom: (start: number, end: number) => void;
  detections?: Detection[];
}) {
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const rows = useMemo(() => {
    if (!data) return [];
    const map = new Map<number, Record<string, number | null>>();
    for (
      let index = 0;
      index < Math.ceil((end - start) / data.bucket_seconds);
      index++
    ) {
      const timestamp =
        Math.round((start + index * data.bucket_seconds) * 1000) / 1000;
      map.set(timestamp, { timestamp });
    }
    for (const point of data.points) {
      const timestamp = Math.round(point.timestamp * 1000) / 1000;
      const row = map.get(timestamp) ?? { timestamp };
      row[key(point)] = point.mean_ms;
      map.set(timestamp, row);
    }
    return [...map.values()].sort(
      (a, b) => Number(a.timestamp) - Number(b.timestamp),
    );
  }, [data, start, end]);
  return (
    <section className="panel training-panel">
      <div className="panel-heading">
        <div>
          <h2>Completed training steps</h2>
          <p>
            Distinct events from each rank, aligned by completion time with the
            telemetry above.
          </p>
        </div>
        <span className="pill">
          {data?.event_count.toLocaleString() ?? 0} recorded steps
        </span>
      </div>
      {!data?.event_count ? (
        <div className="training-empty">
          <strong>Training progress was not recorded in this interval.</strong>
          <p>
            Enable the opt-in step recorder on the workload. Poller readings and
            lifetime averages cannot reconstruct individual completed steps.
          </p>
        </div>
      ) : (
        <>
          <div className="training-summary">
            <div>
              <small>Eligible completed steps</small>
              <strong>{data.valid_count.toLocaleString()}</strong>
            </div>
            <div>
              <small>Steady step P95 · pooled ranks</small>
              <strong>
                {numeric(data.p95_ms)} <span>ms</span>
              </strong>
            </div>
            <div>
              <small>Excluded from steady statistics</small>
              <strong>
                {data.warmup_count.toLocaleString()} <span>warmup</span> ·{" "}
                {data.clock_adjusted_count.toLocaleString()}{" "}
                <span>clock adjusted</span>
              </strong>
            </div>
          </div>
          {data.missing_ranks.length > 0 && (
            <div className="training-empty">
              <strong>
                No completions in this window for{" "}
                {data.missing_ranks.map(label).join(", ")}.
              </strong>
              <p>
                Missing progress does not establish a stalled or failed rank.
              </p>
            </div>
          )}
          <div className="chart-legend">
            {data.ranks.map((rank) => (
              <span key={key(rank)}>
                <i style={{ background: color(rank) }} />
                {label(rank)}
              </span>
            ))}
          </div>
          {data.valid_count > 0 ? (
            <div className="chart-canvas">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={rows}
                  syncId="capture"
                  margin={{ top: 12, right: 22, left: 2, bottom: 0 }}
                  onMouseDown={(event) => {
                    if (typeof event.activeLabel === "number")
                      setDrag([event.activeLabel, event.activeLabel]);
                  }}
                  onMouseMove={(event) => {
                    if (drag && typeof event.activeLabel === "number")
                      setDrag([drag[0], event.activeLabel]);
                  }}
                  onMouseUp={() => {
                    if (drag && drag[0] !== drag[1])
                      onZoom(
                        Math.max(start, Math.min(...drag)),
                        Math.min(end, Math.max(...drag) + data.bucket_seconds),
                      );
                    setDrag(null);
                  }}
                >
                  {detections.map((item) => (
                    <ReferenceArea
                      key={item.id}
                      x1={item.first_at}
                      x2={item.last_at}
                      strokeOpacity={0}
                      fill={
                        item.state === "ib_contention" ? "#cf5548" : "#b57b15"
                      }
                      fillOpacity={0.12}
                    />
                  ))}
                  <CartesianGrid stroke="#edf1f6" vertical={false} />
                  <XAxis
                    dataKey="timestamp"
                    type="number"
                    domain={[start, end]}
                    tickFormatter={clock}
                    tick={{ fontSize: 11, fill: "#8b98aa" }}
                    minTickGap={50}
                  />
                  <YAxis
                    domain={[0, "auto"]}
                    tick={{ fontSize: 11, fill: "#8b98aa" }}
                    width={54}
                    unit=" ms"
                  />
                  <Tooltip
                    labelFormatter={(value) =>
                      `${clock(Number(value))} UTC · mean of eligible completions in bucket`
                    }
                    formatter={(value, name) => [
                      `${Number(value).toFixed(1)} ms`,
                      name,
                    ]}
                  />
                  {data.ranks.map((rank) => (
                    <Line
                      key={key(rank)}
                      dataKey={key(rank)}
                      name={label(rank)}
                      type="linear"
                      stroke={color(rank)}
                      dot={{ r: 2, strokeWidth: 0, fill: color(rank) }}
                      connectNulls={false}
                      isAnimationActive={false}
                      strokeWidth={2}
                    />
                  ))}
                  {drag && (
                    <ReferenceArea
                      x1={Math.min(...drag)}
                      x2={Math.max(...drag)}
                      fill="#5779dd"
                      fillOpacity={0.12}
                    />
                  )}
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="training-empty">
              Only excluded events were recorded; no steady timing estimate is
              available.
            </div>
          )}
          <div className="table-scroll">
            <table className="node-table training-table">
              <thead>
                <tr>
                  <th>Rank / session</th>
                  <th>Recorded / eligible</th>
                  <th>Step mean / P95</th>
                  <th>Examples / measured step-second</th>
                  <th>Last completion · UTC</th>
                </tr>
              </thead>
              <tbody>
                {data.ranks.map((rank) => (
                  <tr key={key(rank)}>
                    <td>
                      <strong>
                        {rank.node_id} · rank {rank.rank}
                      </strong>
                      <small>{rank.training_session_id}</small>
                      <small>{rank.timing_methods.join(", ")}</small>
                    </td>
                    <td>
                      {rank.event_count.toLocaleString()} /{" "}
                      {rank.valid_count.toLocaleString()}
                      <small>
                        {rank.warmup_count} warmup · {rank.clock_adjusted_count}{" "}
                        clock adjusted
                      </small>
                    </td>
                    <td>
                      {numeric(rank.mean_ms)} / {numeric(rank.p95_ms)} ms
                    </td>
                    <td>
                      {numeric(rank.items_per_measured_second)}
                      <small>
                        Local examples ÷ sum of eligible step durations
                      </small>
                    </td>
                    <td>
                      {clock(rank.last_completed_at)}
                      <small>Original completion time</small>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="training-footnote">
            Synchronized wall timing waits for GPU completion and can affect
            workload performance. Durations include input generation,
            forward/backward and optimizer work; they do not isolate collective
            time. Per-rank rates exclude gaps outside measured steps and are not
            total job throughput. Wall-clock alignment across nodes requires
            synchronized host clocks. No baseline or network cause is inferred.
          </div>
        </>
      )}
    </section>
  );
}
