"use client";

import { useEffect, useRef, useState } from "react";
import type { Incident, IncidentPage } from "../lib/types";
import { sourceName } from "./charts";
import { healthNames } from "./health";

const preferenceKey = "lens.browser-alerts.enabled.v1";
const seenKey = "lens.browser-alerts.seen.v1";
const recent = (now: number, timestamp: number | null, age = 30) =>
  timestamp !== null && now - timestamp >= -1 && now - timestamp <= age;

export function RunAlerts({
  runId,
  onInspect,
  cluster = false,
}: {
  runId: string;
  onInspect: (node: string, start: number, end: number, runId?: string) => void;
  cluster?: boolean;
}) {
  const [result, setResult] = useState<IncidentPage | null>(null);
  const [error, setError] = useState("");
  const [browserError, setBrowserError] = useState("");
  const [permission, setPermission] = useState<
    NotificationPermission | "unsupported"
  >("unsupported");
  const [enabled, setEnabled] = useState(false);
  const enabledRef = useRef(false);
  enabledRef.current = enabled;

  useEffect(() => {
    if (!("Notification" in window)) return;
    setPermission(Notification.permission);
    try {
      setEnabled(
        localStorage.getItem(preferenceKey) === "true" &&
          Notification.permission === "granted",
      );
    } catch {}
  }, []);

  useEffect(() => {
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    let initialized = false;
    let seen = new Set<string>();
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(seenKey) || "[]");
      if (Array.isArray(saved))
        seen = new Set(
          saved.filter((key) => typeof key === "string").slice(-200),
        );
    } catch {}
    setError("");
    setResult(null);
    const load = async () => {
      try {
        // Use server time and a separate window so chart inspection cannot pause alerts.
        let page: IncidentPage;
        if (cluster) {
          const response = await fetch("/api/cluster", {
            signal: abort.signal,
            cache: "no-store",
          });
          if (!response.ok) throw new Error("Cluster alerts unavailable");
          page = (await response.json()).incidents;
        } else {
          const path = `/api/runs/${encodeURIComponent(runId)}`;
          const detail = await fetch(path, {
            signal: abort.signal,
            cache: "no-store",
          });
          if (!detail.ok) throw new Error("Run status is unavailable.");
          const { server_time: now } = await detail.json();
          const query = new URLSearchParams({
            start: String(Math.max(0, now - 300)),
            end: String(now + 1),
            limit: "50",
          });
          const response = await fetch(`${path}/incidents?${query}`, {
            signal: abort.signal,
            cache: "no-store",
          });
          if (!response.ok) throw new Error("Incident alerts are unavailable.");
          page = await response.json();
        }
        if (abort.signal.aborted) return;
        setResult(page);
        setError("");
        if (
          enabledRef.current &&
          "Notification" in window &&
          Notification.permission !== "granted"
        ) {
          setPermission(Notification.permission);
          setEnabled(false);
          setBrowserError(
            "Browser permission is no longer granted. In-app alerts remain available.",
          );
        }
        const ordered = [...page.items].sort(
          (a, b) =>
            (a.recovered_at ?? a.confirmed_at ?? 0) -
            (b.recovered_at ?? b.confirmed_at ?? 0),
        );
        for (const item of ordered) {
          for (const [phase, timestamp] of [
            ["confirmed", item.confirmed_at],
            ["recovered", item.recovered_at],
          ] as const) {
            if (timestamp === null) continue;
            const key = `${item.id}:${phase}:${timestamp}`;
            const fresh = recent(page.server_time, timestamp);
            const currentPhase =
              phase === "confirmed"
                ? item.status === "confirmed" &&
                  recent(page.server_time, item.last_at, 10)
                : item.status === "recovered";
            if (
              initialized &&
              page.mode === "live" &&
              fresh &&
              currentPhase &&
              !seen.has(key) &&
              enabledRef.current &&
              "Notification" in window &&
              Notification.permission === "granted"
            ) {
              try {
                const notification = new Notification(
                  `LENS · ${healthNames[item.fault]} ${phase}`,
                  {
                    body: `${item.run_id || runId} · ${sourceName(item)} · experimental model incident`,
                    tag: key,
                  },
                );
                notification.onclick = () => {
                  window.focus();
                  notification.close();
                };
              } catch {
                setBrowserError(
                  "Browser delivery failed. In-app alerts remain available.",
                );
              }
            }
            seen.add(key);
          }
        }
        // First load is a baseline; reopening a tab never sends existing incidents again.
        initialized = true;
        seen = new Set([...seen].slice(-200));
        try {
          localStorage.setItem(seenKey, JSON.stringify([...seen]));
        } catch {}
      } catch {
        if (!abort.signal.aborted)
          setError(
            "Alert monitoring is unavailable. Incident state is unknown; retrying.",
          );
      } finally {
        if (!abort.signal.aborted) timer = setTimeout(load, 2000);
      }
    };
    load();
    return () => {
      abort.abort();
      clearTimeout(timer);
    };
  }, [runId, cluster]);

  const toggle = async () => {
    if (!("Notification" in window)) return;
    setBrowserError("");
    let next = false;
    try {
      if (!enabled) {
        const value = await Notification.requestPermission();
        setPermission(value);
        next = value === "granted";
        if (!next)
          setBrowserError(
            "Browser permission was not granted. In-app alerts remain available.",
          );
      }
      setEnabled(next);
      try {
        localStorage.setItem(preferenceKey, String(next));
      } catch {}
    } catch {
      setBrowserError(
        "Browser notifications are unavailable. In-app alerts remain available.",
      );
    }
  };
  const page = result?.run_id === runId && !error ? result : null;
  const replay = page?.mode === "replay";
  const active = !replay
    ? (page?.items.filter(
        (item) =>
          item.status === "confirmed" &&
          recent(page.server_time, item.last_at, 10),
      ) ?? [])
    : [];
  const recovered = !replay
    ? (page?.items.filter(
        (item) =>
          item.status === "recovered" &&
          recent(page.server_time, item.recovered_at),
      ) ?? [])
    : [];
  const stale = !replay
    ? (page?.items.filter(
        (item) =>
          item.status === "stale" ||
          (item.status === "confirmed" &&
            !recent(page.server_time, item.last_at, 10)),
      ).length ?? 0)
    : 0;
  const inspect = (item: Incident) =>
    onInspect(
      item.node_id,
      Math.max(0, item.first_at - 20),
      Math.max(item.last_at + 10, item.first_at + 1),
      item.run_id || runId,
    );
  return (
    <section
      className={`panel run-alerts ${active.length ? "abnormal" : ""}`}
      aria-label="Run alerts"
    >
      <div className="panel-heading">
        <div>
          <h2>
            {replay
              ? "Recorded run · live alerts suppressed"
              : cluster
                ? "Cluster alerts"
                : "Live run alerts"}
          </h2>
          <p>
            {cluster ? "All observed live jobs" : "Selected run"} · all nodes ·
            independent of chart filters
          </p>
        </div>
        <button
          className="button"
          onClick={toggle}
          disabled={permission === "unsupported" || replay}
        >
          {replay
            ? "Browser alerts paused for replay"
            : permission === "unsupported"
              ? "Browser alerts unavailable"
              : enabled
                ? "Pause browser alerts"
                : "Enable browser alerts"}
        </button>
      </div>
      <div role={active.length || error ? "alert" : "status"}>
        {error ? (
          <p>{error}</p>
        ) : !page ? (
          <p>Connecting alert monitoring…</p>
        ) : replay ? (
          <p>
            Inspect recorded incidents below. Historical data does not generate
            live notifications.
          </p>
        ) : (
          <>
            {!!active.length && (
              <strong>
                {active.length} confirmed model incident
                {active.length === 1 ? "" : "s"}
              </strong>
            )}
            {[...active, ...recovered].map((item) => (
              <div className={`run-alert ${item.status}`} key={item.id}>
                <span>
                  <b>
                    {healthNames[item.fault]} · {item.status}
                  </b>{" "}
                  · {sourceName(item)}
                </span>
                <button className="text-button" onClick={() => inspect(item)}>
                  Inspect incident
                </button>
              </div>
            ))}
            {!active.length && !recovered.length && (
              <p>
                Monitoring for confirmed incidents. Missing predictions do not
                establish health.
              </p>
            )}
            {!!stale && (
              <p>
                {stale} incident(s) lack recent reliable evidence; recovery is
                unknown.
              </p>
            )}
            {page.pending_predictions > 0 && (
              <p>
                {page.pending_predictions} model outputs await incident
                processing.
              </p>
            )}
            {page.truncated && (
              <p>
                Alert list is incomplete. Review incident history and narrow the
                scope.
              </p>
            )}
          </>
        )}
      </div>
      {browserError && <p role="status">{browserError}</p>}
      {!replay && (
        <p className="training-footnote">
          Experimental model policy. Browser alerts cover new confirmations and
          recoveries while this tab stays open.
        </p>
      )}
    </section>
  );
}
