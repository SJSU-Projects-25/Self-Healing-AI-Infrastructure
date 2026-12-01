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
    path[0] === "runs" &&
    (path.length === 1 ||
      (path.length <= 3 &&
        /^[\w.:-]{1,128}$/u.test(path[1] || "") &&
        (path.length === 2 ||
          ["series", "investigation", "predictions", "health"].includes(
            path[2],
          ))));
  if (!allowed)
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
