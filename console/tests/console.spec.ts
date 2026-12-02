import { expect, test } from "@playwright/test";
import type { Investigation, Run, SourceSummary } from "../lib/types";

const run: Run = {
  cluster_id: "test-cluster",
  run_id: "test-capture",
  job_id: "test-job",
  mode: "live",
  created_at: 200,
  last_received_at: 200,
  first_measurement_at: 100,
  last_measurement_at: 149.9,
  sample_count: 40,
  batch_count: 4,
  data_status: "stale",
  sources: ["g8", "g9"].map((node_id) => ({
    node_id,
    gpu_index: 0,
    sample_count: 20,
    last_measurement_at: 149.9,
    data_status: "stale",
  })),
};
const source = (node_id: string): SourceSummary => ({
  node_id,
  gpu_index: 0,
  samples: 20,
  first_at: 100,
  last_at: 149.9,
  gpu_count: 20,
  gpu_mean: 40,
  gpu_p95: 95,
  gpu_max: 100,
  low_count: 10,
  busy_count: 10,
  memory_peak_mib: 2048,
  gpu_models: [],
  gpu_uuids: [],
  capacity_count: 0,
  capacity_min_mib: null,
  capacity_max_mib: null,
  memory_pct_count: 0,
  memory_peak_pct: null,
  packets_count: 19,
  packets_mean: 100,
  packets_peak: 200,
  wait_count: 19,
  wait_mean: 10,
  wait_peak: 40,
  step_count: 0,
  step_p95: null,
  discards: 0,
  timeouts: 0,
});
function evidence(node: string | null, start = 100, end = 150): Investigation {
  const nodes = node ? [node] : ["g8", "g9"];
  return {
    run_id: run.run_id,
    start,
    end,
    snapshot: 40,
    bucket_seconds: 10,
    samples: nodes.length * 20,
    gpu_mean: 40,
    low_pct: 50,
    busy_pct: 50,
    gpu_count: nodes.length * 20,
    step_count: 0,
    network_count: nodes.length * 19,
    missing_sources: [],
    peer_spread: {
      max_pp: node ? null : 40,
      paired_buckets: node ? 0 : 5,
      divergent_buckets: node ? 0 : 1,
      timestamp: 120,
      threshold_pp: 25,
    },
    sources: nodes.map(source),
    points: Array.from({ length: 5 }, (_, i) =>
      nodes.map((node_id) => ({
        timestamp: 100 + i * 10,
        node_id,
        gpu_index: 0,
        samples: 4,
        gpu_count: 4,
        gpu: i < 2 ? 0 : 95,
        gpu_min: i < 2 ? 0 : 90,
        gpu_max: i < 2 ? 0 : 100,
        memory: 2000,
        packets: 100,
        wait: 20,
        step: null,
      })),
    ).flat(),
    findings: [
      {
        id: "test-finding",
        kind: "observation",
        title: "Test observed activity",
        detail: "A controlled browser-test observation.",
        evidence: ["40 measured samples were evaluated."],
        next_steps: ["Inspect the same window across peers."],
        start: 110,
        end: 130,
      },
      {
        id: "step-gap",
        kind: "measurement_gap",
        title: "Training slowdown cannot yet be measured",
        detail: "Completed-step measurements are unavailable.",
        evidence: ["No eligible steps."],
        next_steps: ["Instrument completed steps."],
        start: null,
        end: null,
      },
    ],
    method_version: "observation-v1",
  };
}

test.beforeEach(async ({ page }) => {
  await page.route("**/api/runs/test-capture", (route) =>
    route.fulfill({ json: { server_time: 200, run } }),
  );
  await page.route("**/api/runs/test-capture/incidents?*", (route) =>
    route.fulfill({
      json: {
        run_id: "test-capture",
        mode: "live",
        server_time: 200,
        items: [],
        counts: {},
        total: 0,
        truncated: false,
        pending_predictions: 0,
        can_acknowledge: false,
      },
    }),
  );
  await page.route("**/api/runs/test-capture/health?*", (route) => {
    const params = new URL(route.request().url()).searchParams;
    const node = params.get("node_id");
    return route.fulfill({
      json: {
        run_id: "test-capture",
        mode: "live",
        start: Number(params.get("start")),
        end: Number(params.get("end")),
        server_time: 200,
        snapshot: 40,
        model_version: "fixture-model",
        minimum_duration_seconds: 5,
        maximum_gap_seconds: 1.5,
        bucket_seconds: 5,
        bucket_count: 10,
        sources: (node ? [node] : ["g8", "g9"]).map((node_id) => ({
          node_id,
          gpu_index: 0,
        })),
        buckets: [],
        detections: [],
        detection_count: 0,
        detections_truncated: false,
        notifications_enabled: false,
      },
    });
  });
  await page.route("**/api/runs/test-capture/predictions?*", (route) =>
    route.fulfill({
      json: {
        run_id: "test-capture",
        model: null,
        summary: {
          sample_count: 40,
          processed_count: 0,
          statuses: {},
          states: {},
        },
        queue: {
          pending: 0,
          processing: 0,
          completed: 0,
          failed: 0,
          oldest_pending_seconds: null,
        },
        items: [],
        next_cursor: null,
      },
    }),
  );
  await page.route("**/api/runs", (route) =>
    route.fulfill({
      json: { server_time: 200, items: [run], next_cursor: null },
    }),
  );
  await page.route("**/api/runs/test-capture/investigation?*", (route) => {
    const params = new URL(route.request().url()).searchParams;
    return route.fulfill({
      json: evidence(
        params.get("node_id"),
        Number(params.get("start")),
        Number(params.get("end")),
      ),
    });
  });
});

test("ML panel displays real-response probabilities and scoped eligibility without claiming incidents", async ({
  page,
}) => {
  await page.route("**/api/runs/test-capture/predictions?*", (route) => {
    const node = new URL(route.request().url()).searchParams.get("node_id");
    return route.fulfill({
      json: {
        run_id: "test-capture",
        model: {
          model_version: "fixture-model",
          feature_version: "fixture-features",
          stage: "experimental",
          alerts_enabled: false,
        },
        summary: {
          sample_count: node ? 20 : 40,
          processed_count: node ? 20 : 40,
          statuses: { predicted: node ? 10 : 20, warming_up: node ? 10 : 20 },
          states: { healthy: node ? 6 : 12, ib_contention: node ? 4 : 8 },
        },
        queue: {
          pending: 0,
          processing: 0,
          failed: 0,
          completed: 4,
          oldest_pending_seconds: null,
        },
        items: [
          {
            sample_id: "prediction-1",
            node_id: node || "g8",
            gpu_index: 0,
            measured_at: 149,
            status: "predicted",
            reason: null,
            predicted_state: "ib_contention",
            probabilities: {
              healthy: 0.06,
              allreduce_pause: 0,
              ib_contention: 0.94,
            },
            step_source: "completed_step",
            processed_at: 201,
          },
        ],
        next_cursor: null,
      },
    });
  });
  await page.goto("/?view=overview");
  const panel = page.locator(".predictions-panel");
  await expect(panel).toContainText("94.0%");
  await expect(panel).toContainText("Experimental model");
  await expect(panel).toContainText(
    "Incident confirmation and browser alerts are shown separately",
  );
  await expect(panel).toContainText("20 / 40");
  await page.getByLabel("Node filter").selectOption("g9");
  await expect(panel).toContainText("10 / 20");
  await expect(panel.locator("tbody")).toContainText("g9");
  const refreshed = page.waitForRequest(
    (request) =>
      request.url().includes("/predictions?") &&
      new URL(request.url()).searchParams.get("node_id") === "g9",
  );
  await page
    .getByRole("button", { name: "Refresh telemetry", exact: true })
    .click();
  await refreshed;
});

test("saved captures open on measured time and evidence is inspectable by keyboard", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/?view=overview");
  await expect(
    page.getByRole("heading", { name: "Are the GPUs working together?" }),
  ).toBeVisible();
  await expect(
    page.getByText("40 valid observations", { exact: false }),
  ).toBeVisible();
  await expect(page.locator(".window-stamp")).toContainText("00:01:40");
  await page.getByRole("button", { name: /Test observed activity/ }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Suggested checks" }),
  ).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("node selection refetches the same interval and exposes missing impact data", async ({
  page,
}) => {
  await page.goto("/?view=overview");
  await page
    .getByRole("heading", { name: "Are the GPUs working together?" })
    .waitFor();
  const sourceLegend = () =>
    page
      .locator(".chart-legend span")
      .filter({ hasText: "g9 · GPU 0" })
      .first()
      .locator("i");
  const originalColor = await sourceLegend().evaluate(
    (element) => getComputedStyle(element).backgroundColor,
  );
  await page.getByLabel("Node filter").selectOption("g9");
  await expect
    .poll(() =>
      sourceLegend().evaluate(
        (element) => getComputedStyle(element).backgroundColor,
      ),
    )
    .toBe(originalColor);
  await expect(
    page.getByRole("button", { name: "Inspect g8", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Inspect g9", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText("20 valid observations", { exact: false }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Instrumentation", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Completed-step timing", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Fabric diagnosis", exact: true }),
  ).toBeVisible();
});

test("capture list search and report export work without browser credentials", async ({
  page,
}) => {
  await page.goto("/?view=overview");
  await page
    .getByRole("heading", { name: "Are the GPUs working together?" })
    .waitFor();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export evidence" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("lens-test-capture-evidence.json");
  await page.getByRole("button", { name: /Job captures/ }).click();
  await page.getByLabel("Search job captures").fill("no-matching-job");
  await expect(
    page.getByRole("button", { name: "test-capture", exact: true }),
  ).toHaveCount(0);
  await page.getByLabel("Search job captures").fill("test-job");
  await expect(
    page.getByRole("button", { name: "test-capture", exact: true }),
  ).toBeVisible();
});

test("API failure and empty workspace are actionable", async ({ page }) => {
  await page.route("**/api/runs", (route) =>
    route.fulfill({ status: 503, json: { error: "API offline" } }),
  );
  await page.goto("/?view=overview");
  await expect(
    page
      .getByRole("alert")
      .filter({ hasText: "Telemetry could not be loaded" }),
  ).toContainText("API offline");
  await page.route("**/api/runs", (route) =>
    route.fulfill({ json: { server_time: 200, items: [], next_cursor: null } }),
  );
  await page.getByRole("button", { name: "Retry", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "No captures received" }),
  ).toBeVisible();
});

test("phone layout stays within the viewport", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/?view=overview");
  await page
    .getByRole("heading", { name: "Are the GPUs working together?" })
    .waitFor();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  await expect(page.getByLabel("Node filter")).toBeVisible();
});

test("manual inspection preserves the fractional end of a saved capture", async ({
  page,
}) => {
  await page.goto("/?view=overview");
  await page
    .getByRole("heading", { name: "Are the GPUs working together?" })
    .waitFor();
  await page.getByRole("button", { name: /Capture window/ }).click();
  await expect(page.getByLabel("Window end UTC")).toHaveValue(/\.901$/);
  const nextRequest = page.waitForRequest(
    (request) =>
      request.url().includes("/investigation?") &&
      new URL(request.url()).searchParams.get("end") === "149.901",
  );
  await page.getByRole("button", { name: "Apply window", exact: true }).click();
  await nextRequest;
  await expect(
    page.getByText("40 valid observations", { exact: false }),
  ).toBeVisible();
});

test("inventory displays matched capacity and device changes without inferring efficiency", async ({
  page,
}) => {
  await page.route("**/api/runs/test-capture/investigation?*", (route) => {
    const data = evidence("g8");
    Object.assign(data.sources[0], {
      gpu_models: ["Fixture GPU"],
      gpu_uuids: ["GPU-first-device", "GPU-second-device"],
      capacity_count: 20,
      capacity_min_mib: 4096,
      capacity_max_mib: 8192,
      memory_pct_count: 18,
      memory_peak_pct: 75,
    });
    return route.fulfill({ json: data });
  });
  await page.goto("/?view=overview");
  await page
    .getByRole("heading", { name: "Are the GPUs working together?" })
    .waitFor();
  await page
    .getByRole("button", { name: "Instrumentation", exact: true })
    .click();
  const inventory = page.locator(".inventory-panel");
  await expect(inventory).toContainText("Fixture GPU");
  await expect(inventory).toContainText("GPU-second-device");
  await expect(inventory).toContainText("4.00–8.00 GiB observed capacity");
  await expect(inventory).toContainText("75.0%");
  await expect(inventory).toContainText(
    "18 matched used/capacity observations",
  );
  await expect(inventory).toContainText("Multiple device identities");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
});

test("older captures expose unknown device context instead of a memory percentage", async ({
  page,
}) => {
  await page.goto("/?view=overview");
  await page
    .getByRole("heading", { name: "Are the GPUs working together?" })
    .waitFor();
  await page
    .getByRole("button", { name: "Instrumentation", exact: true })
    .click();
  const inventory = page.locator(".inventory-panel");
  await expect(
    inventory.getByText("Model not recorded", { exact: true }),
  ).toHaveCount(2);
  await expect(
    inventory.getByText("Capacity not recorded", { exact: true }),
  ).toHaveCount(2);
  await expect(
    inventory.getByText("0 matched used/capacity observations", {
      exact: true,
    }),
  ).toHaveCount(2);
});

test("distinct training steps remain visible without GPU samples and follow the node filter", async ({
  page,
}) => {
  await page.route("**/api/runs", (route) =>
    route.fulfill({
      json: {
        server_time: 200,
        next_cursor: null,
        items: [
          {
            ...run,
            sources: [],
            sample_count: 0,
            progress_count: 20,
            training_sources: [
              { training_session_id: "test-session", node_id: "g8", rank: 0 },
              { training_session_id: "test-session", node_id: "g9", rank: 1 },
            ],
          },
        ],
      },
    }),
  );
  await page.route("**/api/runs/test-capture/investigation?*", (route) => {
    const node = new URL(route.request().url()).searchParams.get("node_id");
    const data = evidence(node);
    Object.assign(data, { samples: 0, gpu_count: 0, sources: [], points: [] });
    const ranks = ["g8", "g9"]
      .filter((value) => !node || value === node)
      .map((node_id) => ({
        training_session_id: "test-session",
        node_id,
        rank: node_id === "g8" ? 0 : 1,
        event_count: 10,
        valid_count: node_id === "g8" ? 8 : 7,
        warmup_count: 2,
        clock_adjusted_count: node_id === "g8" ? 0 : 1,
        mean_ms: node_id === "g8" ? 100 : 200,
        p95_ms: node_id === "g8" ? 100 : 200,
        max_ms: node_id === "g8" ? 100 : 200,
        measured_ms: 800,
        items_processed: 128,
        items_per_measured_second: node_id === "g8" ? 160 : 80,
        first_completed_at: 110,
        last_completed_at: 140,
        timing_methods: ["cuda-synchronized-wall-v1"],
      }));
    data.training = {
      snapshot: 20,
      event_count: ranks.length * 10,
      valid_count: ranks.reduce((sum, rank) => sum + rank.valid_count, 0),
      warmup_count: ranks.length * 2,
      clock_adjusted_count: node ? 0 : 1,
      p95_ms: 200,
      bucket_seconds: 10,
      ranks,
      missing_ranks: [],
      points: ranks.map((rank) => ({
        ...rank,
        timestamp: 120,
        valid_count: 3,
        mean_ms: rank.mean_ms,
        max_ms: rank.max_ms,
      })),
    };
    return route.fulfill({ json: data });
  });
  await page.goto("/?view=overview");
  const panel = page.locator(".training-panel");
  await expect(panel).toContainText("20 recorded steps");
  await expect(panel).toContainText("160");
  await expect(panel).toContainText("cuda-synchronized-wall-v1");
  await expect(panel).toContainText("not total job throughput");
  await expect(panel.locator(".recharts-line-dot").first()).not.toHaveCSS(
    "fill",
    "rgb(255, 255, 255)",
  );
  await page.getByLabel("Node filter").selectOption("g8");
  await expect(panel).toContainText("10 recorded steps");
  await expect(panel.locator("tbody tr")).toHaveCount(1);
  await page
    .getByRole("button", { name: "Instrumentation", exact: true })
    .click();
  await expect(
    page.locator(".coverage-row").filter({ hasText: "Completed-step timing" }),
  ).toContainText("8 steps");
});

test("recorded model detections show node timelines, chart bands and scoped evidence", async ({
  page,
}) => {
  await page.route("**/api/runs/test-capture/health?*", (route) => {
    const params = new URL(route.request().url()).searchParams;
    const start = Number(params.get("start")),
      end = Number(params.get("end"));
    return route.fulfill({
      json: {
        run_id: "test-capture",
        mode: "replay",
        start,
        end,
        server_time: 200,
        snapshot: 40,
        model_version: "fixture-model",
        minimum_duration_seconds: 5,
        maximum_gap_seconds: 1.5,
        bucket_seconds: (end - start) / 10,
        bucket_count: 10,
        sources: [{ node_id: "g8", gpu_index: 0 }],
        buckets: [
          {
            node_id: "g8",
            gpu_index: 0,
            index: 4,
            states: { ib_contention: 20, healthy: 2 },
          },
        ],
        detections: [
          {
            id: "detection-1",
            node_id: "g8",
            gpu_index: 0,
            state: "ib_contention",
            first_at: 115,
            last_at: 125,
            observations: 20,
            recovery: "observed",
            recovered_at: 130,
            step_sources: ["legacy_replay_proxy"],
          },
        ],
        detection_count: 1,
        detections_truncated: false,
        notifications_enabled: false,
      },
    });
  });
  await page.goto("/?view=overview");
  const health = page.getByRole("region", {
    name: "Model health and detections",
  });
  await expect(health).toContainText("20 IB contention");
  await expect(health).toContainText(
    "Recorded evidence · not a current cluster alert",
  );
  await expect(health).toContainText("Recovery observed");
  await expect(health).toContainText("legacy replay step proxy");
  await expect(
    health.getByRole("button", { name: /20 IB contention, 2 Healthy/ }),
  ).toBeVisible();
  await expect(page.locator(".recharts-reference-area")).toHaveCount(3);
  const request = page.waitForRequest((req) => {
    if (!req.url().includes("/investigation?")) return false;
    const params = new URL(req.url()).searchParams;
    return (
      params.get("node_id") === "g8" &&
      params.get("start") === "105" &&
      params.get("end") === "140"
    );
  });
  await health
    .getByRole("button", { name: /IB contention.*Recovery observed/ })
    .click();
  await request;
  await expect(page.getByLabel("Node filter")).toHaveValue("g8");
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(health).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
});

test("failed model health reads remain unknown instead of healthy", async ({
  page,
}) => {
  await page.route("**/api/runs/test-capture/health?*", (route) =>
    route.fulfill({
      status: 503,
      json: { error: "Worker evidence unavailable" },
    }),
  );
  await page.goto("/?view=overview");
  await expect(
    page.getByText("Worker evidence unavailable Retrying. Health is unknown."),
  ).toBeVisible();
  await expect(
    page.getByText("No abnormal model observations in this window", {
      exact: true,
    }),
  ).toHaveCount(0);
});

test("durable incident history shows context and acknowledgement without resolving health", async ({
  page,
}) => {
  let acknowledged = false;
  const item = {
    id: "10000000-0000-4000-8000-000000000001",
    model_version: "fixture-model",
    policy_version: "incident-v1",
    node_id: "g8",
    gpu_index: 0,
    fault: "ib_contention",
    status: "recovered",
    first_at: 110,
    last_at: 140,
    last_abnormal_at: 130,
    confirmed_at: 115,
    recovered_at: 140,
    evidence: {
      abnormal_observations: 40,
      step_sources: ["legacy_replay_proxy"],
      confirmation_context: {
        windows: [
          {
            seconds: 300,
            observations: 30,
            observed_span_seconds: 15,
            states: { healthy: 19, ib_contention: 11 },
          },
          {
            seconds: 600,
            observations: 30,
            observed_span_seconds: 15,
            states: { healthy: 19, ib_contention: 11 },
          },
        ],
      },
    },
    acknowledged_at: null,
  };
  await page.route("**/api/runs/test-capture/incidents?*", (route) =>
    route.fulfill({
      json: {
        run_id: "test-capture",
        mode: "replay",
        server_time: 200,
        items: [{ ...item, acknowledged_at: acknowledged ? 200 : null }],
        counts: { recovered: 1 },
        total: 1,
        truncated: false,
        pending_predictions: 0,
        can_acknowledge: true,
      },
    }),
  );
  await page.route(
    "**/api/runs/test-capture/incidents/10000000-0000-4000-8000-000000000001",
    (route) =>
      route.fulfill({
        json: {
          incident: item,
          event_count: 3,
          events_truncated: false,
          events: [
            {
              id: "event-1",
              kind: "confirmed",
              measured_at: 115,
              recorded_at: 200,
              detail: { reason: "sustained_abnormal_evidence" },
            },
          ],
        },
      }),
  );
  await page.route(
    "**/api/runs/test-capture/incidents/*/acknowledge",
    (route) => {
      expect(route.request().method()).toBe("POST");
      expect(route.request().headers().authorization).toBeUndefined();
      acknowledged = true;
      return route.fulfill({ json: { acknowledged: true } });
    },
  );
  await page.goto("/?view=overview");
  const panel = page.getByRole("region", { name: "Persistent incidents" });
  await expect(panel).toContainText(
    "Historical incidents, not current cluster alerts",
  );
  await panel
    .getByRole("button", { name: "Transition history", exact: true })
    .click();
  await expect(panel).toContainText(
    "Preceding 5 minutes: 30 observations, 15.0s observed span (partial history)",
  );
  await expect(panel).toContainText("Preceding 10 minutes");
  await expect(panel).toContainText("sustained abnormal evidence");
  await panel.getByRole("button", { name: "Acknowledge", exact: true }).click();
  await expect(
    panel.getByRole("button", { name: "Acknowledged", exact: true }),
  ).toBeDisabled();
  await expect(panel.locator(".incident-status")).toHaveText("recovered");
  await page.reload();
  await expect(
    panel.getByRole("button", { name: "Acknowledged", exact: true }),
  ).toBeDisabled();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
});

test("local acknowledgement proxy rejects cross-origin and unknown writes", async ({
  request,
}) => {
  const path =
    "/api/runs/test-capture/incidents/10000000-0000-4000-8000-000000000001/acknowledge";
  expect(
    (
      await request.post(path, {
        headers: { Origin: "https://untrusted.example" },
      })
    ).status(),
  ).toBe(403);
  expect((await request.post(path)).status()).toBe(403);
  expect(
    (
      await request.post("/api/runs/test-capture/delete", {
        headers: { Origin: "http://127.0.0.1:3000" },
      })
    ).status(),
  ).toBe(404);
});

async function mockBrowserAlerts(
  page: import("@playwright/test").Page,
  denied = false,
) {
  await page.addInitScript(
    ({ denied }) => {
      const target = window as unknown as {
        alertDeliveries: { title: string; tag: string }[];
        alertPermissionRequests: number;
      };
      target.alertDeliveries = [];
      target.alertPermissionRequests = 0;
      class BrowserNotification {
        static permission: NotificationPermission = "default";
        static async requestPermission() {
          target.alertPermissionRequests++;
          this.permission = denied ? "denied" : "granted";
          return this.permission;
        }
        constructor(title: string, options: { tag: string }) {
          target.alertDeliveries.push({ title, tag: options.tag });
        }
        close() {}
      }
      Object.defineProperty(window, "Notification", {
        value: BrowserNotification,
        configurable: true,
      });
    },
    { denied },
  );
}

const alertIncident = {
  id: "20000000-0000-4000-8000-000000000001",
  model_version: "fixture-model",
  policy_version: "incident-v1",
  node_id: "g8",
  gpu_index: 0,
  fault: "ib_contention",
  status: "confirmed",
  first_at: 185,
  last_at: 200,
  last_abnormal_at: 200,
  confirmed_at: 195,
  recovered_at: null as number | null,
  evidence: { abnormal_observations: 30, step_sources: ["completed_step"] },
  acknowledged_at: null,
};

test("run banner and opt-in browser alerts follow confirmation/recovery once across paused filters", async ({
  page,
}) => {
  await mockBrowserAlerts(page);
  await page.clock.install();
  let phase = "empty";
  await page.route("**/api/runs/test-capture/incidents?*", (route) => {
    const query = new URL(route.request().url()).searchParams;
    const item = {
      ...alertIncident,
      status: phase,
      ...(phase === "recovered" ? { recovered_at: 199 } : {}),
    };
    const items =
      phase !== "empty" &&
      Number(query.get("end")) > 185 &&
      !query.has("node_id")
        ? [item]
        : [];
    return route.fulfill({
      json: {
        run_id: run.run_id,
        mode: "live",
        server_time: 200,
        items,
        counts: items.length ? { [phase]: 1 } : {},
        total: items.length,
        truncated: false,
        pending_predictions: 0,
        can_acknowledge: false,
      },
    });
  });
  await page.goto("/?view=overview");
  const banner = page.getByRole("region", { name: "Run alerts", exact: true });
  await expect(banner).toContainText("Monitoring for confirmed incidents");
  expect(
    await page.evaluate(
      () =>
        (window as unknown as { alertPermissionRequests: number })
          .alertPermissionRequests,
    ),
  ).toBe(0);
  await banner
    .getByRole("button", { name: "Enable browser alerts", exact: true })
    .click();
  await expect(
    banner.getByRole("button", { name: "Pause browser alerts", exact: true }),
  ).toBeVisible();
  await page.getByLabel("Node filter").selectOption("g9");
  phase = "confirmed";
  await page.clock.fastForward(2500);
  await expect(banner).toContainText("1 confirmed model incident", {
    timeout: 1000,
  });
  await expect(banner).toContainText("g8");
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (window as unknown as { alertDeliveries: unknown[] }).alertDeliveries
            .length,
      ),
    )
    .toBe(1);
  await page.clock.fastForward(11000);
  expect(
    await page.evaluate(
      () =>
        (window as unknown as { alertDeliveries: unknown[] }).alertDeliveries
          .length,
    ),
  ).toBe(1);
  phase = "recovered";
  await page.clock.fastForward(6000);
  await expect(banner).toContainText("IB contention · recovered");
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (window as unknown as { alertDeliveries: unknown[] }).alertDeliveries
            .length,
      ),
    )
    .toBe(2);
  await page.reload();
  await expect(banner).toContainText("IB contention · recovered");
  await page.clock.fastForward(6000);
  expect(
    await page.evaluate(
      () =>
        (window as unknown as { alertDeliveries: unknown[] }).alertDeliveries
          .length,
    ),
  ).toBe(0);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
});

for (const mode of ["replay", "stale", "stale-status", "future"] as const) {
  test(`${mode} evidence never creates a new browser notification`, async ({
    page,
  }) => {
    await mockBrowserAlerts(page);
    await page.clock.install();
    let items: (typeof alertIncident)[] = [];
    await page.route("**/api/runs/test-capture/incidents?*", (route) =>
      route.fulfill({
        json: {
          run_id: run.run_id,
          mode: mode === "replay" ? "replay" : "live",
          server_time: 200,
          items,
          counts: items.length ? { confirmed: 1 } : {},
          total: items.length,
          truncated: false,
          pending_predictions: 0,
        },
      }),
    );
    await page.goto("/?view=overview");
    const banner = page.getByRole("region", {
      name: "Run alerts",
      exact: true,
    });
    await expect(banner).toContainText(
      mode === "replay"
        ? "Historical data does not generate live notifications"
        : "Monitoring for confirmed incidents",
    );
    if (mode !== "replay")
      await banner
        .getByRole("button", { name: "Enable browser alerts", exact: true })
        .click();
    else await expect(banner.getByRole("button")).toBeDisabled();
    items = [
      {
        ...alertIncident,
        ...(mode === "stale"
          ? { confirmed_at: 100, last_at: 110 }
          : mode === "stale-status"
            ? { confirmed_at: 185, last_at: 185, status: "stale" }
            : mode === "future"
              ? { confirmed_at: 250, last_at: 250 }
              : {}),
      },
    ];
    await page.clock.fastForward(6000);
    if (mode !== "replay")
      await expect(banner).toContainText("recovery is unknown");
    expect(
      await page.evaluate(
        () =>
          (window as unknown as { alertDeliveries: unknown[] }).alertDeliveries
            .length,
      ),
    ).toBe(0);
  });
}

test("browser permission denial preserves in-app alerts and monitor errors never claim recovery", async ({
  page,
}) => {
  await mockBrowserAlerts(page, true);
  await page.clock.install();
  let failed = false;
  await page.route("**/api/runs/test-capture/incidents?*", (route) =>
    route.fulfill(
      failed
        ? { status: 503, json: { error: "offline" } }
        : {
            json: {
              run_id: run.run_id,
              mode: "live",
              server_time: 200,
              items: [alertIncident],
              counts: { confirmed: 1 },
              total: 1,
              truncated: false,
              pending_predictions: 0,
            },
          },
    ),
  );
  await page.goto("/?view=overview");
  const banner = page.getByRole("region", { name: "Run alerts", exact: true });
  await expect(banner).toContainText("1 confirmed model incident");
  await banner
    .getByRole("button", { name: "Enable browser alerts", exact: true })
    .click();
  await expect(banner).toContainText("Browser permission was not granted");
  await expect(banner).toContainText("1 confirmed model incident");
  failed = true;
  await page.clock.fastForward(6000);
  await expect(banner).toContainText("Incident state is unknown; retrying");
  await expect(banner).not.toContainText("recovered");
});

test("browser notifications preserve transition order without resending a recovered incident's confirmation", async ({
  page,
}) => {
  await mockBrowserAlerts(page);
  await page.clock.install();
  let items: (typeof alertIncident)[] = [];
  await page.route("**/api/runs/test-capture/incidents?*", (route) =>
    route.fulfill({
      json: {
        run_id: run.run_id,
        mode: "live",
        server_time: 200,
        items,
        counts: items.length ? { confirmed: 1, recovered: 1 } : {},
        total: items.length,
        truncated: false,
        pending_predictions: 0,
      },
    }),
  );
  await page.goto("/?view=overview");
  const banner = page.getByRole("region", { name: "Run alerts", exact: true });
  await expect(banner).toContainText("Monitoring for confirmed incidents");
  await banner
    .getByRole("button", { name: "Enable browser alerts", exact: true })
    .click();
  items = [
    {
      ...alertIncident,
      id: "20000000-0000-4000-8000-000000000002",
      first_at: 195,
      confirmed_at: 200,
    },
    {
      ...alertIncident,
      first_at: 170,
      confirmed_at: 175,
      last_abnormal_at: 189,
      last_at: 194,
      recovered_at: 194,
      status: "recovered",
    },
  ];
  await page.clock.fastForward(6000);
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (window as unknown as { alertDeliveries: unknown[] }).alertDeliveries
            .length,
      ),
    )
    .toBe(2);
  const events = await page.evaluate(() =>
    (
      window as unknown as { alertDeliveries: { tag: string }[] }
    ).alertDeliveries.map((event) => event.tag),
  );
  expect(events[0]).toContain(":recovered:194");
  expect(events[1]).toContain(":confirmed:200");
});

test("an older evidence deep link loads its actual job outside the first run page", async ({
  page,
}) => {
  const older = {
    ...run,
    run_id: "older-protected-job",
    compacted_before: 120,
  };
  await page.route("**/api/runs/older-protected-job", (r) =>
    r.fulfill({ json: { server_time: 200, run: older } }),
  );
  await page.goto("/?run=older-protected-job&view=overview&start=110&end=130");
  await expect(page.locator(".retention-notice")).toContainText(
    "Ordinary detail before",
  );
  await expect(
    page.getByRole("link", { name: "Open complete summary history" }),
  ).toHaveAttribute("href", "/?history=older-protected-job");
  await expect(page).toHaveURL(/run=older-protected-job/);
});
