import { expect, test } from "@playwright/test";
import type { Workspace, History } from "../lib/types";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/scheduler", (route) =>
    route.fulfill({
      json: {
        cluster_id: "sjsu",
        server_time: 1796169600,
        status: "missing",
        received_at: null,
        snapshot: null,
        history: [],
      },
    }),
  );
});

function fixture(reporting = true): Workspace {
  const now = 1796169600;
  return {
    cluster_id: "sjsu",
    server_time: now,
    truncated: false,
    queue: { pending: 0, processing: 0, completed: 40, failed: 0 },
    runs: [
      {
        cluster_id: "sjsu",
        run_id: "gpu-job-42",
        job_id: "42",
        mode: "live",
        created_at: now - 300,
        last_received_at: now,
        first_measurement_at: now - 300,
        last_measurement_at: now,
        sample_count: 1200,
        batch_count: 40,
        data_status: reporting ? "fresh" : "stale",
        collection_state: reporting ? "collecting" : "stopped",
        sources: [
          {
            node_id: "g2",
            gpu_index: 0,
            sample_count: 600,
            last_measurement_at: now,
            data_status: reporting ? "fresh" : "stale",
          },
        ],
      },
    ],
    sources: [
      {
        run_id: "gpu-job-42",
        job_id: "42",
        node_id: "g2",
        gpu_index: 0,
        last_at: reporting ? now : now - 3600,
        reporting,
        data_status: reporting ? "fresh" : "stale",
        collection_state: reporting ? "collecting" : "stopped",
        gpu_util_pct: 92,
        gpu_mem_used_mb: 1024,
        gpu_context: { memory_total_mib: 16384, memory_quality: null },
        prediction: {
          status: "predicted",
          predicted_state: "healthy",
          reason: null,
          measured_at: now - 5,
          model_version: "saved-model-v1",
        },
      },
    ],
    incidents: {
      run_id: "cluster",
      mode: "live",
      server_time: now,
      items: [],
      counts: {},
      total: 0,
      truncated: false,
      pending_predictions: 0,
      can_acknowledge: false,
    },
  };
}
function series(workspace: Workspace): History {
  const source = { run_id: "gpu-job-42", node_id: "g2", gpu_index: 0 };
  return {
    start: workspace.server_time - 300,
    end: workspace.server_time,
    bucket_seconds: 5,
    sources: [source],
    points: Array.from({ length: 60 }, (_, i) => ({
      ...source,
      timestamp: workspace.server_time - 300 + i * 5,
      observations: 10,
      metrics: Object.fromEntries(
        Object.entries({
          gpu_util_pct: 70 + (i % 20),
          gpu_memory_pct: 25,
          packet_rate: 20000 + i * 100,
          wait_rate: 20 + (i % 4),
        }).map(([k, mean]) => [k, { mean, min: mean, max: mean, count: 10 }]),
      ),
    })),
    model_points: [
      {
        ...source,
        timestamp: workspace.server_time - 5,
        model_version: "saved-model-v1",
        statuses: { predicted: 10 },
        states: { healthy: 10 },
      },
    ],
    training: [
      {
        run_id: source.run_id,
        node_id: "g2",
        timestamp: workspace.server_time - 5,
        mean_ms: 24,
        max_ms: 31,
        count: 20,
      },
    ],
    evidence: [],
    truncated: false,
    note: "Aligned statistics; gaps are unknown.",
  };
}

test("default workspace shows live coverage and charts without selecting a capture", async ({
  page,
}) => {
  const workspace = fixture();
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/api/cluster", (r) => r.fulfill({ json: workspace }));
  await page.route("**/api/cluster/history?*", (r) =>
    r.fulfill({ json: series(workspace) }),
  );
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Live cluster workspace" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", {
      name: "Reporting GPUs have healthy model labels",
    }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "GPU activity", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Model evidence over time" }),
  ).toBeVisible();
  await expect(page.locator(".model-timeline-cells a")).toHaveCount(60);
  await expect(
    page.getByRole("heading", { name: "Cluster alerts" }),
  ).toBeVisible();
  await page.getByLabel("Node", { exact: true }).selectOption("g2");
  await expect(page.locator(".workspace-inventory").last()).toContainText(
    "92%",
  );
  const meanChart = page.locator(".workspace-chart").filter({
    has: page.getByRole("heading", {
      name: "Completed training steps · mean",
    }),
  });
  await expect(
    meanChart.locator(".recharts-line-dot").first(),
  ).not.toHaveAttribute("fill", "#fff");
  await page.screenshot({
    path: "test-results/workspace-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({
    path: "test-results/workspace-mobile.png",
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  expect(errors).toEqual([]);
});

test("stopped collection cannot display stale healthy labels as current health", async ({
  page,
}) => {
  const workspace = fixture(false);
  await page.route("**/api/cluster", (r) => r.fulfill({ json: workspace }));
  await page.route("**/api/cluster/history?*", (r) =>
    r.fulfill({
      json: {
        ...series(workspace),
        points: [],
        training: [],
        model_points: [],
      },
    }),
  );
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "No collectors reporting" }),
  ).toBeVisible();
  await expect(
    page.getByText("No current classification", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText("completed", { exact: true })).toBeVisible();
  await expect(
    page.getByText("scripts/start_monitoring.sh -- <your workload command>"),
  ).toBeVisible();
});

test("cluster alerts cover another job independently of the chart filter", async ({
  page,
}) => {
  const workspace = fixture();
  workspace.incidents.items = [
    {
      id: "11111111-1111-4111-8111-111111111111",
      run_id: "another-job",
      node_id: "g4",
      gpu_index: 0,
      fault: "ib_contention",
      status: "confirmed",
      first_at: workspace.server_time - 10,
      last_at: workspace.server_time,
      confirmed_at: workspace.server_time - 5,
      recovered_at: null,
      last_abnormal_at: workspace.server_time,
      model_version: "saved-model-v1",
      policy_version: "incident-v1",
      evidence: { abnormal_observations: 20, step_sources: ["completed_step"] },
      acknowledged_at: null,
    },
  ];
  workspace.incidents.counts = { confirmed: 1 };
  workspace.incidents.total = 1;
  await page.route("**/api/cluster", (r) => r.fulfill({ json: workspace }));
  await page.route("**/api/**/history?*", (r) =>
    r.fulfill({ json: series(workspace) }),
  );
  await page.goto("/");
  await page.getByLabel("Job", { exact: true }).selectOption("gpu-job-42");
  await expect(page.getByLabel("Run alerts")).toContainText(
    "1 confirmed model incident",
  );
  await page.getByRole("button", { name: "Inspect incident" }).click();
  await expect(page).toHaveURL(/run=another-job/);
});

test("background polling keeps charts mounted through slow requests and errors", async ({
  page,
}) => {
  await page.clock.install();
  const workspace = fixture();
  let statusCalls = 0;
  let historyCalls = 0;
  let pending: import("@playwright/test").Route | undefined;
  let documentRequests = 0;
  page.on("request", (request) => {
    if (request.isNavigationRequest() && request.frame() === page.mainFrame())
      documentRequests++;
  });
  await page.route("**/api/cluster", (route) =>
    route.fulfill({
      json: {
        ...workspace,
        server_time: workspace.server_time + ++statusCalls * 5,
      },
    }),
  );
  await page.route("**/api/cluster/history?*", async (route) => {
    historyCalls++;
    if (historyCalls === 2) {
      pending = route;
      return;
    }
    await route.fulfill({ json: series(workspace) });
  });
  await page.goto("/");
  const chart = page.locator(".workspace-chart .recharts-wrapper").first();
  await expect(chart).toBeVisible();
  const original = await chart.elementHandle();
  await page.getByLabel("Node", { exact: true }).focus();
  await page.evaluate(() => window.scrollTo(0, 600));
  await page.clock.runFor(5100);
  await expect.poll(() => historyCalls).toBe(2);
  await page.clock.runFor(5100);
  expect(historyCalls).toBe(2);
  expect(await original!.evaluate((el) => el.isConnected)).toBeTruthy();
  await expect(page.getByLabel("Node", { exact: true })).toBeFocused();
  expect(await page.evaluate(() => window.scrollY)).toBe(600);
  await pending!.fulfill({
    status: 503,
    json: { error: "Temporary chart outage" },
  });
  await expect(
    page.getByRole("alert").filter({ hasText: "Temporary chart outage" }),
  ).toContainText("Charts show the last successful update");
  expect(await original!.evaluate((el) => el.isConnected)).toBeTruthy();
  await page.clock.runFor(5100);
  await expect.poll(() => historyCalls).toBe(3);
  await expect(
    page.getByText("Temporary chart outage", { exact: false }),
  ).toHaveCount(0);
  expect(await original!.evaluate((el) => el.isConnected)).toBeTruthy();
  expect(documentRequests).toBe(1);
  await expect(page.getByLabel("Monitoring coverage")).toContainText(
    "1 reporting node · 1 GPU",
  );
  await expect(page.getByLabel("Monitoring coverage")).toContainText(
    "Detailed GPU/IB collectors cover allocated jobs only",
  );
});

test("recorded history stays mounted without polling when live status advances", async ({
  page,
}) => {
  await page.clock.install();
  const workspace = fixture();
  let historyCalls = 0;
  let statusCalls = 0;
  await page.route("**/api/cluster", (route) =>
    route.fulfill({
      json: {
        ...workspace,
        server_time: workspace.server_time + ++statusCalls * 5,
      },
    }),
  );
  await page.route("**/api/runs", (route) =>
    route.fulfill({
      json: {
        server_time: workspace.server_time,
        items: workspace.runs,
        next_cursor: null,
      },
    }),
  );
  await page.route("**/api/runs/gpu-job-42", (route) =>
    route.fulfill({
      json: { server_time: workspace.server_time, run: workspace.runs[0] },
    }),
  );
  await page.route("**/api/runs/gpu-job-42/history?*", (route) => {
    historyCalls++;
    return route.fulfill({ json: series(workspace) });
  });
  await page.goto("/?history=gpu-job-42");
  const chart = page.locator(".workspace-chart .recharts-wrapper").first();
  await expect(chart).toBeVisible();
  const original = await chart.elementHandle();
  await page.clock.runFor(11000);
  await expect.poll(() => statusCalls).toBeGreaterThan(1);
  expect(historyCalls).toBe(1);
  expect(await original!.evaluate((el) => el.isConnected)).toBeTruthy();
});

function schedulerFixture(): import("../lib/types").SchedulerView {
  const now = fixture().server_time;
  return {
    cluster_id: "sjsu",
    server_time: now,
    status: "fresh",
    received_at: now,
    snapshot: {
      observed_at: now,
      controller_updated_at: now - 30,
      dropped_snapshots: 0,
      jobs: { RUNNING: 15, PENDING: 2 },
      pending_reasons: { Resources: 2 },
      nodes: Array.from({ length: 70 }, (_, index) => ({
        node_id: index === 0 ? "g2" : `node-${index}`,
        aliases: index === 0 ? ["g2", "g2.hpc.coe"] : [`node-${index}`],
        partitions: index < 45 ? ["gpuqs"] : ["cpuqs"],
        states: index === 1 ? ["DOWN", "NOT_RESPONDING"] : ["IDLE"],
        gpu_resources: index < 45 ? "gpu:p100:1" : null,
        configured_gpus: index < 45 ? 1 : 0,
        allocated_gpus: index === 0 ? 1 : 0,
        configured_cpus: 56,
        allocated_cpus: index === 0 ? 2 : 0,
        scheduler_memory_mb: 250000,
        reserved_memory_mb: 8192,
        reported_free_memory_mb: index === 1 ? null : 12345,
        reported_cpu_load: index === 1 ? null : 1.95,
        boot_at: now - 86400,
        reason: index === 1 ? "Maintenance" : null,
      })),
    },
    history: [
      {
        timestamp: Math.floor(now / 300) * 300,
        metrics: {
          allocated_gpus: { count: 1, sum: 1, min: 1, max: 1, mean: 1 },
          down_nodes: { count: 1, sum: 1, min: 1, max: 1, mean: 1 },
        },
      },
    ],
  };
}

test("all-node scheduler view filters real inventory and distinguishes model coverage", async ({
  page,
}) => {
  const workspace = fixture();
  workspace.sources[0].node_id = "g2.hpc.coe";
  const scheduler = schedulerFixture();
  await page.route("**/api/cluster", (r) => r.fulfill({ json: workspace }));
  await page.route("**/api/cluster/history?*", (r) =>
    r.fulfill({ json: series(workspace) }),
  );
  await page.route("**/api/scheduler", (r) => r.fulfill({ json: scheduler }));
  await page.goto("/");
  await page.getByRole("button", { name: "All nodes", exact: true }).click();
  const panel = page.getByLabel("Cluster scheduler inventory");
  await expect(panel.getByRole("button")).toHaveCount(70);
  await expect(panel).toContainText("70 of 70 nodes");
  await panel.getByText(/Node resources & detailed-collector coverage/).click();
  await expect(
    panel.getByRole("link", { name: /92% activity · Healthy/ }),
  ).toHaveCount(1);
  await expect(
    panel.getByText("No detailed collector · model not evaluated", {
      exact: true,
    }),
  ).toHaveCount(69);
  await page.getByLabel("Scheduler state").selectOption("gpu");
  await expect(panel.getByRole("button")).toHaveCount(45);
  await page.getByLabel("Scheduler state").selectOption("unavailable");
  await expect(panel.getByRole("button")).toHaveCount(1);
  await expect(panel).toContainText("Maintenance");
  await page.getByLabel("Scheduler state").selectOption("");
  await page.getByLabel("Scheduler partition").selectOption("cpuqs");
  await expect(panel.getByRole("button")).toHaveCount(25);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
});

test("stale scheduler snapshots retain inventory but withhold current resource readings", async ({
  page,
}) => {
  const workspace = fixture();
  const scheduler = schedulerFixture();
  scheduler.status = "stale";
  await page.route("**/api/cluster", (r) => r.fulfill({ json: workspace }));
  await page.route("**/api/cluster/history?*", (r) =>
    r.fulfill({ json: series(workspace) }),
  );
  await page.route("**/api/scheduler", (r) => r.fulfill({ json: scheduler }));
  await page.goto("/");
  await page.getByRole("button", { name: "All nodes", exact: true }).click();
  const panel = page.getByLabel("Cluster scheduler inventory");
  await expect(panel).toContainText("current measurements are withheld");
  await panel.getByText(/Node resources & detailed-collector coverage/).click();
  await expect(panel).not.toContainText("12,345 MB");
  await expect(panel.getByRole("button")).toHaveCount(70);
});

test("GPU metrics and ML are primary while all-node inventory is a secondary view", async ({
  page,
}) => {
  const workspace = fixture();
  let schedulerCalls = 0;
  await page.route("**/api/cluster", (r) => r.fulfill({ json: workspace }));
  await page.route("**/api/cluster/history?*", (r) =>
    r.fulfill({ json: series(workspace) }),
  );
  await page.route("**/api/scheduler", (r) => {
    schedulerCalls++;
    return r.fulfill({ json: schedulerFixture() });
  });
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "GPU activity", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Model evidence over time" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Cluster alerts" }),
  ).toBeVisible();
  await expect(page.getByLabel("Cluster scheduler inventory")).toHaveCount(0);
  expect(schedulerCalls).toBe(0);
  const chart = await page.locator(".workspace-chart").first().elementHandle();
  const alerts = await page.getByLabel("Run alerts").elementHandle();
  await page.getByRole("button", { name: "All nodes", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "All nodes", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByLabel("Cluster scheduler inventory").getByRole("button"),
  ).toHaveCount(70);
  await expect(
    page.getByRole("heading", { name: "GPU activity", exact: true }),
  ).toBeHidden();
  expect(await chart!.evaluate((el) => el.isConnected)).toBeTruthy();
  expect(await alerts!.evaluate((el) => el.isConnected)).toBeTruthy();
  await page
    .getByRole("button", { name: "Live GPU & ML", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Model evidence over time" }),
  ).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Cluster alerts" }),
  ).toBeVisible();
  expect(await chart!.evaluate((el) => el.isConnected)).toBeTruthy();
  await expect(page.getByLabel("Cluster scheduler inventory")).toHaveCount(0);
});
