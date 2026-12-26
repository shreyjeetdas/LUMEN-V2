export type Row = Record<string, any>;
export const modes = ["bm25", "vector", "hybrid", "rerank"];
export const labels = ["BM25", "Vector", "Hybrid", "Hybrid + reranking"];
export async function api(
  path: string,
  method = "GET",
  data?: unknown,
  signal?: AbortSignal,
  progress?: (stage: string) => void,
  stream?: (piece: string) => void,
) {
  const form = data instanceof FormData;
  const res = await fetch("/api/v1/" + path, {
    method,
    signal,
    headers: form
      ? {}
      : {
          "Content-Type": "application/json",
          Accept: progress ? "application/x-ndjson" : "application/json",
        },
    body: form ? data : JSON.stringify(data),
  });
  if (
    progress &&
    res.body &&
    res.headers.get("content-type")?.includes("application/x-ndjson")
  ) {
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw Error("Response interrupted");
      const lines = (buffer + value).split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.error) throw Error(event.error);
        if (event.stage) {
          stream?.("");
          progress(event.stage + "…");
        }
        if (event.delta) stream?.(event.delta);
        if (event.result) return event.result;
      }
    }
  }
  const result = await res.json();
  if (!res.ok) throw Error(result.error || result.detail || "Request failed");
  return result;
}
export function download(name: string, text: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text]));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}
