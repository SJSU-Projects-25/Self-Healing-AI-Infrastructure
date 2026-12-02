"use client";
import { useEffect, useState } from "react";
import Console from "./console";
import Cluster from "./cluster";

export default function Page() {
  const [investigation, setInvestigation] = useState<boolean | null>(null);
  useEffect(() => {
    const query = new URLSearchParams(location.search);
    setInvestigation(
      query.has("run") ||
        ["overview", "jobs", "coverage"].includes(query.get("view") || ""),
    );
  }, []);
  if (investigation === null)
    return (
      <main className="cluster-main">
        <p>Connecting to LENS…</p>
      </main>
    );
  return investigation ? <Console /> : <Cluster />;
}
