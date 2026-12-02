"use client";

import { useEffect, useRef, useState } from "react";
import type { IncidentDetail, IncidentPage } from "../lib/types";
import { clock, sourceName } from "./charts";
import { healthNames } from "./health";

export function IncidentPanel({
  runId,
  start,
  end,
  node,
  revision,
  onSelect,
}: {
  runId: string;
  start: number;
  end: number;
  node: string;
  revision: number;
  onSelect: (node: string, start: number, end: number) => void;
}) {
  const [result, setResult] = useState<{
    scope: string;
    data: IncidentPage;
  } | null>(null);
  const [error, setError] = useState("");
  const [actionError, setActionError] = useState("");
  const [busy, setBusy] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [detail, setDetail] = useState<{
    scope: string;
    data: IncidentDetail;
  } | null>(null);
  const scope = `${runId}|${start}|${end}|${node}`;
  const activeScope = useRef(scope);
  activeScope.current = scope;
  useEffect(() => {
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    setError("");
    setActionError("");
    setDetail(null);
    const load = async () => {
      try {
        const query = new URLSearchParams({
          start: String(start),
          end: String(end),
          limit: "50",
        });
        if (node) query.set("node_id", node);
        const response = await fetch(
          `/api/runs/${encodeURIComponent(runId)}/incidents?${query}`,
          { signal: abort.signal, cache: "no-store" },
        );
        const body = await response.json();
        if (!response.ok)
          throw new Error(body.error || "Incident history is unavailable.");
        if (!abort.signal.aborted) {
          setResult({ scope, data: body });
          setError("");
        }
      } catch (error) {
        if (!abort.signal.aborted)
          setError(
            error instanceof Error
              ? error.message
              : "Incident history is unavailable.",
          );
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(load, 5000);
      }
    };
    load();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [runId, start, end, node, revision, scope, refresh]);
  const current = result?.scope === scope && !error ? result.data : null;
  const recorded =
    current?.mode === "replay" ||
    (!!current &&
      (current.server_time - end > 30 ||
        (current.items.length > 0 &&
          current.items.every(
            (item) => current.server_time - item.last_at > 30,
          ))));
  const act = async (id: string, ack: boolean) => {
    setBusy(id);
    setActionError("");
    try {
      const response = await fetch(
        `/api/runs/${encodeURIComponent(runId)}/incidents/${id}${ack ? "/acknowledge" : ""}`,
        { method: ack ? "POST" : "GET", cache: "no-store" },
      );
      const body = await response.json();
      if (!response.ok)
        throw new Error(body.error || "Incident action failed. Retry safely.");
      if (activeScope.current !== scope) return;
      if (ack) setRefresh((n) => n + 1);
      else setDetail({ scope, data: body });
    } catch (error) {
      if (activeScope.current !== scope) return;
      setActionError(
        error instanceof Error ? error.message : "Incident action failed.",
      );
    } finally {
      if (activeScope.current === scope) setBusy("");
    }
  };
  return (
    <section className="panel incident-panel" aria-label="Persistent incidents">
      <div className="panel-heading">
        <div>
          <h2>Incident history</h2>
          <p>
            Persistent source incidents · experimental model policy ·{" "}
            {recorded ? "recorded evidence" : "recent evidence"}
          </p>
        </div>
        <span className="pill">{current?.total ?? "—"} incidents</span>
      </div>
      {!current ? (
        <p className="training-empty" role="status">
          {error
            ? `${error} Retrying; incident state is unknown.`
            : "Loading incident history…"}
        </p>
      ) : (
        <>
          <div className="incident-counts">
            {["suspected", "confirmed", "recovered", "stale", "dismissed"].map(
              (status) => (
                <span key={status}>
                  <b>{current.counts[status] || 0}</b>{" "}
                  {status === "dismissed" ? "unconfirmed / dismissed" : status}
                </span>
              ),
            )}
          </div>
          {recorded && (
            <p className="incident-note">
              Historical incidents, not current cluster alerts. Status and
              acknowledgement survive refresh and worker restarts.
            </p>
          )}
          {current.pending_predictions > 0 && (
            <p className="incident-note" role="status">
              {current.pending_predictions} model outputs await incident
              processing. This view may be incomplete.
            </p>
          )}
          {!current.items.length && (
            <p className="training-empty">
              No persisted incidents overlap this window. Missing data or
              pending inference does not establish health.
            </p>
          )}
          <div className="incident-list">
            {current.items.map((item) => (
              <article className={`incident-card ${item.status}`} key={item.id}>
                <div className="incident-card-heading">
                  <div>
                    <strong>{healthNames[item.fault]}</strong>
                    <p>
                      {sourceName(item)} · first observed {clock(item.first_at)}{" "}
                      UTC
                    </p>
                  </div>
                  <span className={`incident-status ${item.status}`}>
                    {item.status === "stale" ? "Evidence stale" : item.status}
                  </span>
                </div>
                <p>
                  {item.evidence.abnormal_observations} abnormal observations ·{" "}
                  {(item.last_abnormal_at - item.first_at).toFixed(1)}s
                  first-to-last abnormal evidence
                  {item.recovered_at
                    ? ` · recovery confirmed ${clock(item.recovered_at)} UTC`
                    : " · recovery not confirmed"}
                </p>
                <small>
                  Incident {item.id.slice(0, 8)} · {item.policy_version} ·{" "}
                  {item.model_version}
                  {item.evidence.step_sources.includes("legacy_replay_proxy")
                    ? " · legacy replay step proxy"
                    : ""}
                </small>
                <div className="incident-actions">
                  <button
                    className="button"
                    onClick={() =>
                      onSelect(
                        item.node_id,
                        Math.max(0, item.first_at - 20),
                        Math.max(item.last_at + 10, item.first_at + 1),
                      )
                    }
                  >
                    Inspect measurements
                  </button>
                  <button
                    className="button"
                    disabled={busy === item.id}
                    onClick={() => act(item.id, false)}
                  >
                    Transition history
                  </button>
                  <button
                    className="button"
                    disabled={
                      !!item.acknowledged_at ||
                      !current.can_acknowledge ||
                      busy === item.id
                    }
                    onClick={() => act(item.id, true)}
                  >
                    {item.acknowledged_at ? "Acknowledged" : "Acknowledge"}
                  </button>
                </div>
              </article>
            ))}
          </div>
          {current.truncated && (
            <p className="incident-note">
              Showing the latest 50 of {current.total}. Narrow the node or time
              window.
            </p>
          )}
          {!current.can_acknowledge && (
            <p className="incident-note">
              Acknowledgement requires a separate operator credential on the
              console server.
            </p>
          )}
        </>
      )}
      {actionError && (
        <p className="training-empty" role="alert">
          {actionError}
        </p>
      )}
      {detail?.scope === scope && (
        <div
          className="incident-detail"
          aria-label="Incident transition history"
        >
          <div className="detection-heading">
            <h3>
              Incident {detail.data.incident.id.slice(0, 8)} · transitions
            </h3>
            <button className="text-button" onClick={() => setDetail(null)}>
              Close history
            </button>
          </div>
          <ol>
            {detail.data.events.map((event) => (
              <li key={event.id}>
                <strong>{event.kind.replaceAll("_", " ")}</strong> · evidence{" "}
                {clock(event.measured_at)} UTC{" "}
                <span>
                  {event.detail.reason.replaceAll("_", " ")} · recorded{" "}
                  {new Date(event.recorded_at * 1000)
                    .toISOString()
                    .replace("T", " ")
                    .slice(0, 19)}{" "}
                  UTC
                </span>
              </li>
            ))}
          </ol>
          {detail.data.events_truncated && (
            <p className="incident-note">
              Latest 100 of {detail.data.event_count} transitions.
            </p>
          )}
          <h3>Model context at confirmation</h3>
          {detail.data.incident.evidence.confirmation_context?.windows.map(
            (window) => (
              <p key={window.seconds}>
                Preceding {window.seconds / 60} minutes: {window.observations}{" "}
                observations, {window.observed_span_seconds.toFixed(1)}s
                observed span
                {window.observed_span_seconds < window.seconds - 1.5
                  ? " (partial history)"
                  : ""}
                .{" "}
                {Object.entries(window.states)
                  .map(([state, n]) => `${n} ${healthNames[state] || state}`)
                  .join(" · ")}
                .
                {Object.entries(window.statuses || {})
                  .filter(([status]) => status !== "predicted")
                  .map(
                    ([status, n]) => ` ${n} ${healthNames[status] || status}.`,
                  )
                  .join("")}{" "}
                Gaps within that span may remain.
              </p>
            ),
          ) || (
            <p>
              No confirmation context: this incident has not been confirmed.
            </p>
          )}
        </div>
      )}
      <p className="training-footnote">
        Confirmation and recovery each require ≥5s of contiguous evidence; short
        healthy interruptions do not create another incident. Missing or stale
        evidence is never recovery. Acknowledgement records review only. Open
        and stale incidents stay listed when their last evidence falls before
        the selected window; recovered and dismissed incidents follow the
        window. Browser alerts are configured above. Email/webhook delivery and
        automated actions remain disabled.
      </p>
    </section>
  );
}
