import { access } from "node:fs/promises";
import { NextRequest, NextResponse } from "next/server";
import { backend } from "../../../lib/backend";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ path?: string[] }> },
) {
  if (
    !/^(localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(
      request.headers.get("host") || "",
    )
  )
    return NextResponse.json(
      { error: "This local console requires a loopback host." },
      { status: 403 },
    );
  const { path = [] } = await context.params;
  const allowed =
    (path.length === 1 && path[0] === "scheduler") ||
    (path[0] === "cluster" &&
      (path.length === 1 || (path.length === 2 && path[1] === "history"))) ||
    (path[0] === "runs" &&
      (path.length === 1 ||
        (path.length <= 3 &&
          /^[\w.:-]{1,128}$/u.test(path[1] || "") &&
          (path.length === 2 ||
            [
              "history",
              "series",
              "investigation",
              "predictions",
              "health",
              "incidents",
            ].includes(path[2])))));
  const incidentDetail =
    path.length === 4 &&
    path[0] === "runs" &&
    /^[\w.:-]{1,128}$/u.test(path[1] || "") &&
    path[2] === "incidents" &&
    /^[a-f0-9-]{36}$/.test(path[3]);
  if (!allowed && !incidentDetail)
    return NextResponse.json({ error: "Not found" }, { status: 404 });
  const allowedQuery = new Set([
    "start",
    "end",
    "node_id",
    "gpu_index",
    "limit",
    "cursor",
    "max_points",
    "bins",
    "model_version",
  ]);
  if (
    [...request.nextUrl.searchParams.keys()].some(
      (key) => !allowedQuery.has(key),
    )
  )
    return NextResponse.json({ error: "Unsupported filter" }, { status: 400 });
  try {
    const result = await backend(
      path.map(encodeURIComponent).join("/"),
      request.nextUrl.search,
    );
    if (path.length === 3 && path[2] === "incidents" && result.status === 200) {
      let enabled = false;
      const file = process.env.LENS_OPERATOR_TOKEN_FILE;
      if (file) {
        try {
          await access(file);
          enabled = true;
        } catch {}
      }
      result.data.can_acknowledge = enabled;
    }
    return NextResponse.json(result.data, {
      status: result.status,
      headers: { "Cache-Control": "no-store" },
    });
  } catch {
    return NextResponse.json(
      {
        error:
          "Cannot connect to telemetry. Check the local API and reader credential.",
      },
      { status: 503 },
    );
  }
}

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ path?: string[] }> },
) {
  const host = request.headers.get("host") || "";
  const origin = request.headers.get("origin");
  if (
    !/^(localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(host) ||
    origin !== `${request.nextUrl.protocol}//${host}` ||
    request.headers.get("sec-fetch-site") === "cross-site"
  )
    return NextResponse.json(
      { error: "Acknowledgement requires the same local origin." },
      { status: 403 },
    );
  const { path = [] } = await context.params;
  if (
    path.length !== 5 ||
    path[0] !== "runs" ||
    !/^[\w.:-]{1,128}$/u.test(path[1] || "") ||
    path[2] !== "incidents" ||
    !/^[a-f0-9-]{36}$/.test(path[3]) ||
    path[4] !== "acknowledge" ||
    request.nextUrl.search
  )
    return NextResponse.json({ error: "Not found" }, { status: 404 });
  if (!process.env.LENS_OPERATOR_TOKEN_FILE)
    return NextResponse.json(
      {
        error:
          "Configure a separate operator credential to acknowledge incidents.",
      },
      { status: 503 },
    );
  try {
    const result = await backend(path.map(encodeURIComponent).join("/"), "", {
      operator: true,
      method: "POST",
    });
    return NextResponse.json(result.data, {
      status: result.status,
      headers: { "Cache-Control": "no-store" },
    });
  } catch {
    return NextResponse.json(
      { error: "Acknowledgement could not be saved. Retry safely." },
      { status: 503 },
    );
  }
}
