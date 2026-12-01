"use client";

import { useEffect, useState } from "react";
import type { PredictionPage } from "../lib/types";

const names: Record<string, string> = {
  healthy: "Healthy",
  allreduce_pause: "AllReduce pause",
  ib_contention: "IB contention",
};
const reason = (value: string | null) =>
  value ? value.replaceAll("_", " ") : "";

export function PredictionsPanel({
  runId,
  start,
  end,
  node,
  revision,
}: {
  runId: string;
  start: number;
  end: number;
  node: string;
  revision: number;
}) {
  const [data, setData] = useState<PredictionPage | null>(null);
  const [error, setError] = useState("");
  const scope = `${runId}|${start}|${end}|${node}`;
  const [loadedScope, setLoadedScope] = useState("");
  useEffect(() => {
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    setError("");
    const query = new URLSearchParams({
      start: String(start),
      end: String(end),
      limit: "20",
    });
    if (node) query.set("node_id", node);
    const refresh = async () => {
      try {
        const response = await fetch(
          `/api/runs/${encodeURIComponent(runId)}/predictions?${query}`,
          { signal: abort.signal, cache: "no-store" },
        );
        const body = await response.json();
        if (!response.ok)
          throw new Error(body.error || "Inference results are unavailable.");
        setData(body);
        setLoadedScope(scope);
        setError("");
        if (body.queue.pending || body.queue.processing)
          timer = setTimeout(refresh, 5000);
      } catch (error) {
        if (!abort.signal.aborted) {
          setError(
            error instanceof Error
              ? error.message
              : "Inference results are unavailable.",
          );
          timer = setTimeout(refresh, 10000);
        }
      }
    };
    refresh();
    return () => {
      abort.abort();
      if (timer) clearTimeout(timer);
    };
  }, [runId, start, end, node, scope, revision]);
  const current = data && loadedScope === scope && !error ? data : null;
  const classified = current?.summary.statuses.predicted ?? 0;
  const unavailable = current
    ? current.summary.processed_count - classified
    : 0;
  return (
    <section className="panel predictions-panel">
      <div className="panel-heading">
        <div>
          <h2>ML classifications</h2>
          <p>
            Saved-model outputs for this window. Classifications are
            observations; incident alerts are a separate processing step.
          </p>
        </div>
        <span className="pill">Experimental model</span>
      </div>
      {error ? (
        <div className="training-empty" role="status">
          {error} Retrying inference status.
        </div>
      ) : !current ? (
        <div className="training-empty">Loading model results…</div>
      ) : (
        <>
          {!current.model ? (
            <div className="training-empty">
              <strong>Inference is waiting for a verified model.</strong>
              <p>
                Received measurements remain queued; missing predictions do not
                mean healthy.
              </p>
            </div>
          ) : (
            <>
              <div className="training-summary">
                <div>
                  <small>Measurements classified</small>
                  <strong>
                    {classified.toLocaleString()}{" "}
                    <span>
                      / {current.summary.sample_count.toLocaleString()}
                    </span>
                  </strong>
                </div>
                <div>
                  <small>Warming up / unavailable / unsupported</small>
                  <strong>{unavailable.toLocaleString()}</strong>
                </div>
                <div>
                  <small>Run queue · pending / active / failed</small>
                  <strong>
                    {current.queue.pending} / {current.queue.processing} /{" "}
                    {current.queue.failed}
                  </strong>
                </div>
              </div>
              <div className="prediction-states">
                {Object.entries(names).map(([state, label]) => (
                  <div key={state}>
                    <span>{label}</span>
                    <strong>
                      {(current.summary.states[state] ?? 0).toLocaleString()}
                    </strong>
                    <small>classified observations</small>
                  </div>
                ))}
              </div>
              {!classified && (
                <div className="training-empty">
                  No eligible classifications in this window yet. The worker
                  requires valid GPU/network inputs, completed-step context and
                  30 seconds of contiguous history.
                </div>
              )}
              {current.queue.failed > 0 && (
                <div className="training-empty">
                  <strong>
                    {current.queue.failed} batch(es) need processing attention.
                  </strong>{" "}
                  Failed batches are retained; they are not classified as
                  healthy.
                </div>
              )}
              {current.items.length > 0 && (
                <div className="table-scroll">
                  <table className="node-table">
                    <thead>
                      <tr>
                        <th>Measurement · UTC</th>
                        <th>Source</th>
                        <th>Model output</th>
                        <th>Model score</th>
                        <th>Input context</th>
                      </tr>
                    </thead>
                    <tbody>
                      {current.items.map((item) => (
                        <tr key={item.sample_id}>
                          <td>
                            {new Date(item.measured_at * 1000)
                              .toISOString()
                              .slice(11, 23)}
                            <small>
                              Processed{" "}
                              {new Date(item.processed_at * 1000)
                                .toISOString()
                                .slice(11, 19)}{" "}
                              UTC
                            </small>
                          </td>
                          <td>
                            {item.node_id}
                            <small>GPU {item.gpu_index}</small>
                          </td>
                          <td>
                            <strong>
                              {item.predicted_state
                                ? names[item.predicted_state]
                                : reason(item.status)}
                            </strong>
                            <small>{reason(item.reason)}</small>
                          </td>
                          <td>
                            {item.predicted_state && item.probabilities
                              ? `${((item.probabilities[item.predicted_state] ?? 0) * 100).toFixed(1)}%`
                              : "—"}
                          </td>
                          <td>{reason(item.step_source) || "Unavailable"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <div className="training-footnote">
                Latest {current.items.length} processed measurements shown.
                Version: {current.model.model_version} · Features:{" "}
                {current.model.feature_version}. Scores are classifier
                probabilities, not calibrated reliability. Live step adaptation
                and legacy replay proxies remain experimental. Incident
                confirmation and browser alerts are shown separately. Automated
                actions are disabled.
              </div>
            </>
          )}
        </>
      )}
    </section>
  );
}
