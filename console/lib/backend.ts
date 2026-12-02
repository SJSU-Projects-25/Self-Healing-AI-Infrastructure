import "server-only";
import { readFile } from "node:fs/promises";

export async function backend(
  path: string,
  query = "",
  options: { operator?: boolean; method?: "POST" } = {},
) {
  const base = process.env.LENS_API_URL || "http://127.0.0.1:8000";
  const file = options.operator
    ? process.env.LENS_OPERATOR_TOKEN_FILE
    : process.env.LENS_READER_TOKEN_FILE;
  if (!file) throw new Error("Reader credential file is not configured");
  const token = (await readFile(file, "utf8")).trim();
  if (!/^[A-Za-z0-9_-]{32,256}$/.test(token))
    throw new Error("Reader credential is invalid");
  const response = await fetch(`${base}/api/v1/${path}${query}`, {
    method: options.method || "GET",
    headers: { Authorization: `Bearer ${token}` },
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(12000),
  });
  if (!response.ok)
    return {
      status: response.status,
      data: {
        error:
          response.status === 401
            ? "The console reader credential was rejected."
            : "Telemetry service unavailable. Check the API and database.",
      },
    };
  const body = await response.text();
  if (body.length > 8 * 1024 * 1024) throw new Error("Response too large");
  return { status: 200, data: JSON.parse(body) };
}
