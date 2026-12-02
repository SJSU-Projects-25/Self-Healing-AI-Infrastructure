"use client";

import { useMemo, useState } from "react";
import {
  Area,
  Brush,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Detection, Investigation, Point } from "../lib/types";

export const COLORS = [
  "#5779dd",
  "#0e9c91",
  "#ad6cce",
  "#dd9850",
  "#c9617b",
  "#4d91b7",
];
export const sourceKey = (source: { node_id: string; gpu_index: number }) =>
  `${source.node_id}/${source.gpu_index}`;
export const sourceColor = (source: { node_id: string; gpu_index: number }) => {
  let hash = 0;
  for (const character of sourceKey(source))
    hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
  return COLORS[hash % COLORS.length];
};
export const sourceName = (source: { node_id: string; gpu_index: number }) =>
  `${source.node_id.split(".")[0]} · GPU ${source.gpu_index < 0 ? "unknown" : source.gpu_index}`;
export const clock = (seconds: number) =>
  new Date(seconds * 1000).toISOString().slice(11, 19);
const short = (value: number) =>
  Math.abs(value) >= 1e6
    ? `${(value / 1e6).toFixed(1)}M`
    : Math.abs(value) >= 1000
      ? `${(value / 1000).toFixed(1)}k`
      : value.toFixed(0);
type Row = {
  timestamp: number;
  [key: string]: number | [number, number] | null;
};

export function Timeline({
  data,
  metric,
  title,
  subtitle,
  unit,
  onZoom,
  network = false,
  brush = false,
  detections = [],
}: {
  data: Investigation;
  metric: "gpu" | "memory" | "packets" | "wait" | "step";
  title: string;
  subtitle: string;
  unit: string;
  onZoom: (start: number, end: number) => void;
  network?: boolean;
  brush?: boolean;
  detections?: Detection[];
}) {
  const [drag, setDrag] = useState<[number, number] | null>(null);
  const sources = useMemo(() => {
    if (!network) return data.sources;
    const seen = new Set<string>();
    return data.sources.filter((s) => {
      if (seen.has(s.node_id)) return false;
      seen.add(s.node_id);
      return true;
    });
  }, [data.sources, network]);
  const rows = useMemo(() => {
    const map = new Map<number, Row>();
    const selected = new Set(sources.map(sourceKey));
    for (
      let index = 0;
      index < Math.ceil((data.end - data.start) / data.bucket_seconds);
      index++
    ) {
      const t =
        Math.round((data.start + index * data.bucket_seconds) * 1000) / 1000;
      map.set(t, { timestamp: t });
    }
    for (const point of data.points) {
      const key = sourceKey(point);
      if (!selected.has(key)) continue;
      const t = Math.round(point.timestamp * 1000) / 1000;
      const row = map.get(t) || { timestamp: t };
      row[key] = point[metric];
      if (metric === "gpu")
        row[key + "-range"] =
          point.gpu_min === null || point.gpu_max === null
            ? null
            : [point.gpu_min, point.gpu_max];
      map.set(t, row);
    }
    return [...map.values()].sort((a, b) => a.timestamp - b.timestamp);
  }, [data, sources, metric]);
  const valid = rows.some((r) =>
    sources.some(
      (s) => r[sourceKey(s)] !== undefined && r[sourceKey(s)] !== null,
    ),
  );
  const selection = (from: number, to: number) => {
    const start = Math.max(data.start, Math.min(from, to));
    const end = Math.min(data.end, Math.max(from, to) + data.bucket_seconds);
    if (end - start >= 1) onZoom(start, end);
  };
  return (
    <section className={`panel chart-panel ${brush ? "main-chart" : ""}`}>
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          <p>{subtitle}</p>
        </div>
        <span className="chart-unit">{unit}</span>
      </div>
      <div className="chart-legend">
        {sources.map((s) => (
          <span key={sourceKey(s)}>
            <i style={{ background: sourceColor(s) }} />
            {sourceName(s)}
          </span>
        ))}
      </div>
      {detections.length > 0 && (
        <p className="detection-chart-key">
          Red bands: sustained IB contention · Amber: sustained AllReduce pause
          · model evidence across selected sources
        </p>
      )}
      {!valid ? (
        <div className="chart-empty">
          No eligible measurements in this interval.
        </div>
      ) : (
        <div className={`chart-canvas ${brush ? "tall" : ""}`}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart
              data={rows}
              syncId="capture"
              margin={{ top: 12, right: 22, left: 2, bottom: 0 }}
              onMouseDown={(e) => {
                if (typeof e.activeLabel === "number")
                  setDrag([e.activeLabel, e.activeLabel]);
              }}
              onMouseMove={(e) => {
                if (drag && typeof e.activeLabel === "number")
                  setDrag([drag[0], e.activeLabel]);
              }}
              onMouseUp={() => {
                if (drag && drag[0] !== drag[1]) selection(...drag);
                setDrag(null);
              }}
            >
              <CartesianGrid stroke="#edf1f6" vertical={false} />
              <XAxis
                dataKey="timestamp"
                type="number"
                domain={[data.start, data.end]}
                tickFormatter={clock}
                tick={{ fontSize: 11, fill: "#8b98aa" }}
                tickLine={false}
                axisLine={false}
                minTickGap={50}
                tickCount={6}
              />
              <YAxis
                domain={metric === "gpu" ? [0, 100] : [0, "auto"]}
                tickFormatter={short}
                tick={{ fontSize: 11, fill: "#8b98aa" }}
                tickLine={false}
                axisLine={false}
                width={54}
                tickCount={5}
              />
              <Tooltip
                labelFormatter={(value) => `${clock(Number(value))} UTC`}
                formatter={(value, name) => [
                  Array.isArray(value)
                    ? `${Number(value[0]).toFixed(1)}–${Number(value[1]).toFixed(1)}`
                    : `${Number(value).toLocaleString(undefined, { maximumFractionDigits: 1 })} ${unit}`,
                  name,
                ]}
                contentStyle={{
                  border: "1px solid #dbe3ee",
                  borderRadius: 8,
                  fontSize: 11,
                  boxShadow: "0 5px 20px #14294615",
                }}
              />
              {detections.map((item) => (
                <ReferenceArea
                  key={item.id}
                  x1={item.first_at}
                  x2={item.last_at}
                  strokeOpacity={0}
                  fill={item.state === "ib_contention" ? "#cf5548" : "#b57b15"}
                  fillOpacity={0.12}
                />
              ))}
              {sources.map((s) =>
                metric === "gpu" ? (
                  <Area
                    key={sourceKey(s) + "range"}
                    type="linear"
                    dataKey={sourceKey(s) + "-range"}
                    name={`${sourceName(s)} range`}
                    stroke="none"
                    fill={sourceColor(s)}
                    fillOpacity={0.09}
                    isAnimationActive={false}
                    connectNulls={false}
                    tooltipType="none"
                  />
                ) : null,
              )}
              {sources.map((s) => (
                <Line
                  key={sourceKey(s)}
                  type="linear"
                  dataKey={sourceKey(s)}
                  name={sourceName(s)}
                  stroke={sourceColor(s)}
                  strokeWidth={1.8}
                  dot={false}
                  activeDot={{ r: 3 }}
                  connectNulls={false}
                  isAnimationActive={false}
                />
              ))}
              {drag && (
                <ReferenceArea
                  x1={Math.min(...drag)}
                  x2={Math.max(...drag)}
                  strokeOpacity={0}
                  fill="#5779dd"
                  fillOpacity={0.12}
                />
              )}
              {brush && (
                <Brush
                  dataKey="timestamp"
                  height={20}
                  stroke="#d4deef"
                  fill="#f7f9fd"
                  tickFormatter={clock}
                  travellerWidth={7}
                  onDragEnd={(v) => {
                    if (
                      v.startIndex !== undefined &&
                      v.endIndex !== undefined &&
                      v.endIndex > v.startIndex
                    )
                      selection(
                        rows[v.startIndex].timestamp,
                        rows[v.endIndex].timestamp,
                      );
                  }}
                />
              )}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}
      {brush && (
        <div className="chart-footnote">
          Drag across the chart or use the navigator to investigate an interval.
          Shading preserves observed min–max values. All charts use UTC.
        </div>
      )}
    </section>
  );
}

export function ActivityMap({
  data,
  onSelect,
}: {
  data: Investigation;
  onSelect: (node: string, start: number, end: number) => void;
}) {
  const count = Math.min(
    80,
    Math.max(1, Math.ceil((data.end - data.start) / data.bucket_seconds)),
  );
  const width = (data.end - data.start) / count;
  const map = useMemo(() => {
    const rows = new Map<string, Point[][]>();
    for (const source of data.sources)
      rows.set(
        sourceKey(source),
        Array.from({ length: count }, () => []),
      );
    for (const point of data.points) {
      const index = Math.min(
        count - 1,
        Math.floor((point.timestamp - data.start) / width),
      );
      rows.get(sourceKey(point))?.[index]?.push(point);
    }
    return rows;
  }, [data, count, width]);
  return (
    <section className="panel activity-panel">
      <div className="panel-heading">
        <div>
          <h2>GPU activity across the allocation</h2>
          <p>
            Look for shared quiet periods or a peer that behaves differently.
            Click a cell to inspect.
          </p>
        </div>
        <div className="heat-legend">
          <span>0%</span>
          <i />
          <span>100%</span>
          <b />
          No data
        </div>
      </div>
      <div className="heat-rows">
        {data.sources.map((source) => (
          <div className="heat-row" key={sourceKey(source)}>
            <button
              className="heat-node"
              onClick={() => onSelect(source.node_id, data.start, data.end)}
            >
              {sourceName(source)}
            </button>
            <div
              className="heat-cells"
              style={{
                gridTemplateColumns: `repeat(${count},minmax(1px,1fr))`,
              }}
            >
              {map.get(sourceKey(source))?.map((points, index) => {
                const valid = points.filter((p) => p.gpu !== null);
                const weight = valid.reduce((n, p) => n + p.gpu_count, 0);
                const value = weight
                  ? valid.reduce((n, p) => n + p.gpu! * p.gpu_count, 0) / weight
                  : null;
                return (
                  <button
                    key={index}
                    className="heat-cell"
                    aria-label={`${sourceName(source)} at ${clock(data.start + index * width)}: ${value === null ? "no data" : value.toFixed(0) + "% activity"}`}
                    title={`${clock(data.start + index * width)} UTC · ${value === null ? "No measurement" : value.toFixed(1) + "% GPU activity"}`}
                    style={{
                      background:
                        value === null
                          ? "#edf0f5"
                          : `color-mix(in srgb, #5277d5 ${15 + value * 0.85}%, #f4f7ff)`,
                    }}
                    onClick={() =>
                      onSelect(
                        source.node_id,
                        Math.max(data.start, data.start + index * width - 4),
                        Math.min(
                          data.end,
                          data.start + (index + 1) * width + 4,
                        ),
                      )
                    }
                  />
                );
              })}
            </div>
          </div>
        ))}
      </div>
      <div className="heat-axis">
        <span>{clock(data.start)}</span>
        <span>Activity is kernel presence, not useful compute efficiency</span>
        <span>{clock(data.end)} UTC</span>
      </div>
    </section>
  );
}
