import type { SourceSummary } from "../lib/types";

export function memoryCapacity(source: SourceSummary): string {
  const minimum = source.capacity_min_mib;
  const maximum = source.capacity_max_mib;
  if (minimum == null || maximum == null) return "Capacity not recorded";
  const gib = (value: number) => (value / 1024).toFixed(2);
  return minimum === maximum
    ? `${gib(maximum)} GiB capacity`
    : `${gib(minimum)}–${gib(maximum)} GiB observed capacity`;
}

export function Inventory({ sources }: { sources: SourceSummary[] }) {
  return (
    <section className="panel inventory-panel">
      <div className="panel-heading">
        <div>
          <h2>Observed GPU inventory</h2>
          <p>
            Device facts in the selected window. This covers received samples,
            not the whole cluster or scheduler allocation.
          </p>
        </div>
      </div>
      <div className="table-scroll">
        <table className="node-table inventory-table">
          <thead>
            <tr>
              <th>Node / GPU</th>
              <th>Device identity</th>
              <th>Memory capacity</th>
              <th>Peak memory use</th>
            </tr>
          </thead>
          <tbody>
            {sources.map((source) => (
              <tr key={`${source.node_id}:${source.gpu_index}`}>
                <td>
                  <strong>{source.node_id}</strong>
                  <small>
                    GPU {source.gpu_index} · {source.samples.toLocaleString()}{" "}
                    samples
                  </small>
                </td>
                <td>
                  <strong>
                    {source.gpu_models.length
                      ? source.gpu_models.join(" / ")
                      : "Model not recorded"}
                  </strong>
                  {source.gpu_uuids.length ? (
                    source.gpu_uuids.map((uuid) => (
                      <code key={uuid}>{uuid}</code>
                    ))
                  ) : (
                    <small>UUID not recorded</small>
                  )}
                  {source.gpu_uuids.length > 1 && (
                    <small>
                      Multiple device identities; inspect source replacement or
                      index remapping.
                    </small>
                  )}
                </td>
                <td>
                  <strong>{memoryCapacity(source)}</strong>
                  <small>
                    {source.capacity_count.toLocaleString()} reliable capacity
                    observations
                  </small>
                  {source.capacity_min_mib !== source.capacity_max_mib && (
                    <small>Capacity changed within this window.</small>
                  )}
                </td>
                <td>
                  <strong>
                    {source.memory_peak_pct == null
                      ? "—"
                      : `${source.memory_peak_pct.toFixed(1)}%`}
                  </strong>
                  <small>
                    {source.memory_pct_count.toLocaleString()} matched
                    used/capacity observations
                  </small>
                  <small>
                    Peak of per-sample ratios; does not measure compute
                    efficiency.
                  </small>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
