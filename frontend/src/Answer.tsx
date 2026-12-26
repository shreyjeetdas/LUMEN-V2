import { useEffect, useState } from "react";
import Markdown from "react-markdown";
import remarkMath from "remark-math";
import remarkGfm from "remark-gfm";
import rehypeKatex from "rehype-katex";
import rehypeHighlight from "rehype-highlight";
import "highlight.js/styles/github-dark.css";
import "katex/dist/katex.min.css";
import { Copy, PanelRightOpen } from "lucide-react";
import { Row } from "./api";

const names: Record<string, string> = {
  conversational: "Conversational RAG",
  strict: "Strict Research",
  general: "General AI",
};

function RetryCountdown({ until }: { until: number }) {
  const [now, setNow] = useState(Date.now);
  const remaining = Math.ceil(until * 1000 - now);
  useEffect(() => {
    if (remaining <= 0) return;
    const timer = window.setTimeout(
      () => setNow(Date.now()),
      Math.min(remaining, 1000),
    );
    return () => window.clearTimeout(timer);
  }, [remaining]);
  return remaining > 0
    ? ` · Retry in ${Math.ceil(remaining / 1000)}s`
    : " · Retry window reached";
}

export function Answer({
  m,
  show,
  copy,
}: {
  m: Row;
  show: (row: Row) => void;
  copy: (value: string) => void;
}) {
  const d = m.details;
  const legacy = m.status === "excerpts" && !d.answer_mode;
  const body = legacy
    ? "This earlier response contained only retrieved passages. Open Sources to review them."
    : m.answer;
  const sources = m.sources as Record<string, Row>;
  const cited = ["answered", "partial"].includes(m.status);
  const rendered = cited
    ? body.replace(/\[(S\d+)\]/g, (marker: string, id: string) =>
        sources[id] ? `[${id}](#evidence-${id})` : marker,
      )
    : body;
  return (
    <article className="answer">
      <h3>{m.question}</h3>
      <small>{names[d.answer_mode] || "Earlier chat"}</small>
      {m.status === "supplementary" && (
        <p className="notice">
          General knowledge · No reliable document answer was available.
        </p>
      )}
      {m.status === "partial" && (
        <p className="notice">The sources support only part of this answer.</p>
      )}
      {d.generation_warning && !legacy && m.status !== "supplementary" && (
        <p className="notice">
          {d.generation_warning.startsWith("Citation")
            ? "I couldn't verify the response against the selected sources."
            : d.generation_warning}
          {d.generation?.retry_at && (
            <RetryCountdown until={d.generation.retry_at} />
          )}
        </p>
      )}
      <div className="prose">
        <Markdown
          skipHtml
          remarkPlugins={[remarkMath, remarkGfm]}
          rehypePlugins={[rehypeKatex, rehypeHighlight]}
          components={{
            img: () => null,
            a: ({ href, children }) => {
              const id = href?.match(/^#evidence-(S\d+)$/)?.[1];
              return cited && id && sources[id] ? (
                <button
                  className="badge"
                  title={sources[id].name}
                  onClick={() => show(sources[id])}
                >
                  {id}
                </button>
              ) : (
                <span>{children}</span>
              );
            },
          }}
        >
          {rendered}
        </Markdown>
      </div>
      {d.excerpt && sources[d.excerpt.source] && (
        <blockquote>
          <strong>Source excerpt · No generated answer</strong>
          <p>{d.excerpt.text}</p>
          <button
            className="badge"
            onClick={() => show(sources[d.excerpt.source])}
          >
            {d.excerpt.source}
          </button>
        </blockquote>
      )}
      <div className="row">
        {Object.keys(sources).length > 0 && (
          <details className="grow">
            <summary>Sources ({Object.keys(sources).length})</summary>
            {Object.entries(sources).map(([k, r]) => (
              <button key={k} className="link" onClick={() => show(r)}>
                <PanelRightOpen />
                {k} · {r.name}
              </button>
            ))}
          </details>
        )}
        <button title="Copy" onClick={() => copy(body)}>
          <Copy />
        </button>
      </div>
      <details className="diagnostics">
        <summary>Diagnostics</summary>
        <pre>{JSON.stringify({ ...d, status: m.status }, null, 2)}</pre>
      </details>
    </article>
  );
}
