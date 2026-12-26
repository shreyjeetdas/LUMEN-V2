import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  House,
  Library,
  MessagesSquare,
  ScanSearch,
  ChartNoAxesCombined,
  FlaskConical,
  Settings,
  Plus,
  ArrowUpRight,
  FileText,
  Layers,
  Folder,
  Box,
  UploadCloud,
  Trash2,
  RotateCw,
  Pencil,
  X,
  Send,
  Square,
  ChevronRight,
  MessageSquare,
  Activity,
  HardDrive,
  Check,
} from "lucide-react";
import { Answer } from "./Answer";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { api, download, modes, labels, Row } from "./api";
import "./style.css";
const pages = [
  "Home",
  "Knowledge Library",
  "Chat Workspace",
  "Retrieval Playground",
  "Analytics",
  "Evaluation",
  "Settings",
];
const icons = [
  House,
  Library,
  MessagesSquare,
  ScanSearch,
  ChartNoAxesCombined,
  FlaskConical,
  Settings,
];
function Logo() {
  return (
    <svg
      width="34"
      height="34"
      viewBox="0 0 34 34"
      fill="none"
      stroke="var(--mint)"
      strokeWidth="2.6"
      strokeLinejoin="round"
    >
      <path d="M17 3 32 29H2L17 3Zm0 10 9 16M12 20l5 9" />
    </svg>
  );
}
function Waves() {
  return (
    <svg className="waves" viewBox="0 0 550 200" preserveAspectRatio="none">
      {Array.from({ length: 38 }, (_, i) => (
        <path
          key={i}
          stroke="currentColor"
          strokeWidth=".85"
          opacity={0.25 + i / 70}
          fill="none"
          d={`M0 ${140 + i * 2} C170 ${215 - i * 2},200 ${-110 + i * 6},335 ${73 + i * 2} S485 ${135 - i * 5},590 ${-10 + i * 3}`}
        />
      ))}
    </svg>
  );
}
function Source({ r }: { r: Row }) {
  const quote = r.quotes?.[0] || "";
  const i = quote ? r.body.indexOf(quote) : 0;
  return (
    <article>
      <strong>{r.name}</strong>
      <small>
        {r.page ? "Page " + r.page : "Line " + r.line} · v{r.version}{" "}
        {r.section}
      </small>
      <pre>
        {r.body.slice(0, i)}
        <mark>{quote || r.body}</mark>
        {quote ? r.body.slice(i + quote.length) : ""}
      </pre>
    </article>
  );
}
function App() {
  const [page, go] = useState(0),
    [docs, setDocs] = useState<Row[]>([]),
    [cols, setCols] = useState<Row[]>([]),
    [chats, setChats] = useState<Row[]>([]),
    [models, setModels] = useState<Row>({}),
    [metrics, setMetrics] = useState<Row>({}),
    [settings, setSettings] = useState<Row>({}),
    [online, setOnline] = useState(false);
  const [error, setError] = useState(""),
    [busy, setBusy] = useState(""),
    [drawer, setDrawer] = useState<React.ReactNode>(null);
  const [filter, setFilter] = useState(""),
    [folder, setFolder] = useState(""),
    [selected, setSelected] = useState<string[]>([]),
    [chat, setChat] = useState(""),
    [messages, setMessages] = useState<Row[]>([]),
    [mode, setMode] = useState("hybrid"),
    [query, setQuery] = useState(""),
    [comparison, setComparison] = useState<Row>({});
  const [answerMode, setAnswerMode] = useState(
    localStorage.answerMode || "conversational",
  );
  const [expand, setExpand] = useState(true);
  const [model, setModel] = useState(localStorage.model || ""),
    [light, setLight] = useState(localStorage.light === "true"),
    [runs, setRuns] = useState<Row[]>([]),
    [records, setRecords] = useState<Row[]>([]),
    [split, setSplit] = useState("dev"),
    [benchmark, setBenchmark] = useState("all");
  const [draft, setDraft] = useState("");
  const cloud = model.startsWith("groq/");
  const abort = useRef<AbortController | null>(null),
    input = useRef<HTMLInputElement>(null);
  async function refresh(initial = false) {
    const [d, c, h, a] = await Promise.all(
      ["documents", "collections", "conversations", "analytics/overview"].map(
        (p) => api(p),
      ),
    );
    setDocs(d);
    setCols(c);
    setChats(h);
    setMetrics(a);
    setOnline(true);
    if (initial) {
      setSettings(await api("settings"));
      setRuns(await api("evaluation/results"));
      const m = await api("models");
      setModels(m);
      const preferred =
        m.provider === "groq" && m.groq_models.includes(m.groq_model)
          ? "groq/" + m.groq_model
          : m.provider !== "retrieval" && m.ollama.length
            ? m.ollama.includes(m.default)
              ? m.default
              : m.ollama[0]
            : "retrieval";
      if (!model || model === "groq") setModel(preferred);
      else if (
        model !== "retrieval" &&
        !(cloud
          ? m.groq_models.includes(model.slice(5))
          : m.ollama.includes(model))
      )
        setModel("retrieval");
    }
  }
  useEffect(() => {
    refresh(true).catch((e) => setError(e.message));
    const timer = setInterval(
      () => refresh().catch(() => setOnline(false)),
      3000,
    );
    return () => clearInterval(timer);
  }, []);
  useEffect(() => {
    document.documentElement.classList.toggle("light", light);
    localStorage.light = String(light);
  }, [light]);
  async function run(fn: () => Promise<any>, label = "Working…") {
    setError("");
    setBusy(label);
    try {
      await fn();
      await refresh();
    } catch (e: any) {
      setError(e.name === "AbortError" ? "Request cancelled" : e.message);
    } finally {
      setBusy("");
      setDraft("");
    }
  }
  function change(path: string, method: string, data?: any) {
    return run(() => api(path, method, data));
  }
  function rename(path: string, old = "") {
    const name = prompt("Name", old)?.trim();
    if (name) change(path, old ? "PATCH" : "POST", { name });
  }
  function remove(path: string) {
    if (confirm("Delete this item?"))
      run(async () => {
        await api(path, "DELETE");
        if (path.endsWith("/" + chat)) {
          setChat("");
          setMessages([]);
        }
        setSelected([]);
        setFolder("");
        setComparison({});
        setDrawer(null);
      });
  }
  function upload(files: FileList | null, id?: string) {
    if (!files?.length) return;
    const list = Array.from(files);
    go(1);
    run(async () => {
      const errors = [];
      for (const file of list) {
        const form = new FormData();
        form.append(id ? "file" : "files", file);
        try {
          await api(
            id ? "documents/" + id + "/replace" : "documents/upload",
            "POST",
            form,
          );
        } catch (e: any) {
          errors.push(file.name + " · " + e.message);
        }
      }
      if (errors.length) throw Error(errors.join(", "));
    }, "Uploading…");
  }
  const fileButton = (
    <button className="primary" onClick={() => input.current?.click()}>
      <Plus />
      Add documents
    </button>
  );
  const folders = (
    <select
      aria-label="Collection"
      value={folder}
      onChange={(e) => {
        setFolder(e.target.value);
        setSelected([]);
        setComparison({});
      }}
    >
      <option value="">All collections</option>
      {cols.map((c) => (
        <option key={c.id} value={c.id}>
          {c.name}
        </option>
      ))}
    </select>
  );
  const visible = docs.filter((d) => !folder || d.collections.includes(folder));
  const scope = (
    <>
      {folders}
      <details>
        <summary>
          {selected.length ? selected.length + " selected" : "All documents"}
        </summary>
        <section>
          {visible.map((d) => (
            <label key={d.id}>
              <input
                type="checkbox"
                checked={selected.includes(d.id)}
                onChange={() => {
                  setComparison({});
                  setSelected(
                    selected.includes(d.id)
                      ? selected.filter((x) => x !== d.id)
                      : [...selected, d.id],
                  );
                }}
              />
              {d.name}
            </label>
          ))}
          {!visible.length && "No documents"}
        </section>
      </details>
    </>
  );
  const chooser = (
    <select
      aria-label="Generation model"
      value={model}
      onChange={(e) => {
        setModel(e.target.value);
        localStorage.model = e.target.value;
      }}
    >
      <option value="retrieval">Retrieval only</option>
      {models.ollama?.map((m: string) => (
        <option key={m} value={m}>
          Ollama Local · {m}
        </option>
      ))}
      {models.groq_models?.map((id: string) => (
        <option key={id} value={"groq/" + id}>
          Groq Cloud · {id}
        </option>
      ))}
    </select>
  );
  const modesList = modes.map((m, i) => (
    <option key={m} value={m}>
      {labels[i]}
    </option>
  ));
  function open(id = "") {
    go(2);
    setChat(id);
    setMessages([]);
    setQuery("");
    if (id) run(async () => setMessages(await api("conversations/" + id)));
  }
  function ask() {
    if (!query.trim() || busy) return;
    const payload = {
      question: query,
      docs: selected,
      collections: folder ? [folder] : [],
    };
    const control = new AbortController();
    abort.current = control;
    if (page === 3) {
      setComparison({});
      run(async () => {
        for (const m of modes) {
          const result = await api(
            "search",
            "POST",
            { ...payload, mode: m, expand },
            control.signal,
          );
          setComparison((old) => ({ ...old, [m]: result }));
        }
      }, "Comparing rankings…");
      return;
    }
    if (answerMode === "general" && (!model || model === "retrieval")) {
      setError("Choose a generation model to use General AI.");
      return;
    }
    if (
      cloud &&
      !confirm(
        answerMode === "general"
          ? "Send your question and recent General AI history to Groq cloud?"
          : "Send this question, follow-up context, document names and selected evidence to Groq Cloud? Summaries may send all text of the selected documents across multiple calls.",
      )
    )
      return;
    run(
      async () => {
        const result = await api(
          "chat",
          "POST",
          {
            ...payload,
            mode,
            answer_mode: answerMode,
            conversation: chat || null,
            provider: cloud ? "groq" : model === "retrieval" ? model : "ollama",
            model: cloud ? model.slice(5) : model,
            consent: cloud,
          },
          control.signal,
          setBusy,
          (piece) => setDraft((previous) => (piece ? previous + piece : "")),
        );
        setChat(result.conversation);
        setMessages([...messages, result]);
        setQuery("");
      },
      answerMode === "general" ? "Generating…" : "Retrieving evidence…",
    );
  }
  const composer = (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        ask();
      }}
    >
      <input
        aria-label="Question"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder={
          page === 3
            ? "Enter a question to compare all four methods"
            : answerMode === "general"
              ? "Ask anything…"
              : "Ask about your documents…"
        }
      />
      {busy ? (
        <button type="button" onClick={() => abort.current?.abort()}>
          <Square />
          Stop
        </button>
      ) : (
        <button className="primary" disabled={!query.trim()}>
          <Send />
          {page === 3 ? "Compare" : "Ask"}
        </button>
      )}
    </form>
  );
  function recent(items: Row[], isChat = false) {
    return items.slice(0, 5).map((r) => (
      <div className="line" key={r.id}>
        <button
          className="plain grow"
          onClick={() => (isChat ? open(r.id) : inspect(r))}
        >
          {isChat ? <MessageSquare /> : <FileText />}
          {r.name}
        </button>
        <small>{isChat ? r.created.slice(0, 10) : r.status}</small>
      </div>
    ));
  }
  function inspect(d: Row) {
    run(async () => {
      const path = "documents/" + d.id;
      const chunks = await api(path + "/chunks");
      const preview = chunks.length ? await api(path + "/preview") : [];
      setDrawer(
        <>
          <h2>{d.name}</h2>
          <small>
            {d.filename} · {d.size} bytes · v{d.active} · {d.created} UTC
          </small>
          <small>SHA-256 {d.hash}</small>
          <small>{d.signature}</small>
          <label>
            Replace file
            <input
              type="file"
              onChange={(e) => {
                upload(e.target.files, d.id);
                setDrawer(null);
              }}
            />
          </label>
          {cols.map((c) => (
            <label key={c.id}>
              <input
                type="checkbox"
                defaultChecked={d.collections.includes(c.id)}
                onChange={(e) =>
                  change(
                    "collections/" + c.id + "/" + d.id,
                    e.target.checked ? "POST" : "DELETE",
                  )
                }
              />
              {c.name}
            </label>
          ))}
          <details>
            <summary>Extracted text</summary>
            <pre>{preview.join("\n")}</pre>
          </details>
          <h3>{chunks.length} chunks</h3>
          {chunks.map((r: Row) => (
            <div key={r.id}>
              <small>
                #{r.position + 1} · {r.tokens} tokens · {r.start}–{r.end}
              </small>
              <Source r={{ ...r, name: d.name }} />
            </div>
          ))}
        </>,
      );
    });
  }
  const stats = [
    ["Documents", docs.length, FileText],
    ["Indexed chunks", docs.reduce((n, d) => n + d.count, 0), Layers],
    ["Collections", cols.length, Folder],
    ["Local models", models.ollama?.length ?? "—", Box],
  ] as const;
  return (
    <>
      <aside>
        <div className="brand">
          <Logo />
          LUMEN
        </div>
        <small>WORKSPACE</small>
        {pages.map((p, i) => {
          const Icon = icons[i];
          return (
            <React.Fragment key={p}>
              {i === 4 && <small>INSIGHTS</small>}
              <button
                className={"nav " + (page === i ? "active" : "")}
                onClick={() => {
                  go(i);
                  setDrawer(null);
                  setError("");
                }}
              >
                <Icon />
                {p}
              </button>
            </React.Fragment>
          );
        })}
        <footer>
          <HardDrive />
          <div>
            Local workspace
            <small>{online ? "Backend connected" : "Backend offline"}</small>
          </div>
        </footer>
      </aside>
      <main>
        <header>
          <span>Workspace</span>
          <ChevronRight />
          {pages[page]}
          <div className="grow" />
          <span className="pill">
            <i className={online ? "on" : ""} />
            {online ? "System online" : "Disconnected"}
          </span>
        </header>
        <input
          hidden
          ref={input}
          type="file"
          multiple
          accept=".txt,.pdf,.docx,.md,.markdown"
          onChange={(e) => {
            upload(e.target.files);
            e.target.value = "";
          }}
        />
        <div className="wrap">
          {error && (
            <button className="error" onClick={() => setError("")}>
              {error}
              <X />
            </button>
          )}
          {busy && <p className="loading">{busy}</p>}
          {busy && draft && (
            <section>
              <small>General AI · Generating</small>
              <p style={{ whiteSpace: "pre-wrap" }}>{draft}</p>
            </section>
          )}
          <div className="row heading">
            <h1>{page === 0 ? "Workspace overview" : pages[page]}</h1>
            {page === 1 && fileButton}
          </div>
          {page === 0 && (
            <>
              <div className="hero">
                <Waves />
                <div>
                  <small>LOCAL RESEARCH ASSISTANT</small>
                  <h2>Explore your knowledge base</h2>
                  <p>
                    Search your documents and trace answers back to the source.
                  </p>
                  <div className="row">
                    {fileButton}
                    <button onClick={() => open()}>
                      <MessagesSquare />
                      New chat
                    </button>
                  </div>
                </div>
              </div>
              <div className="stats">
                {stats.map(([t, v, I]) => (
                  <article key={t}>
                    <div className="row">
                      <I />
                      {t}
                    </div>
                    <b>{v}</b>
                  </article>
                ))}
              </div>
              <div className="grid2">
                {["Recent conversations", "Ingestion activity"].map((t, i) => (
                  <section key={t}>
                    <div className="row">
                      <h3>{t}</h3>
                      <button className="link" onClick={() => go(i ? 1 : 2)}>
                        View all <ArrowUpRight />
                      </button>
                    </div>
                    {(i ? docs : chats).length ? (
                      recent(i ? docs : chats, !i)
                    ) : (
                      <div className="empty">
                        {i ? <Layers /> : <MessagesSquare />}
                        <strong>
                          {i ? "No documents yet" : "No conversations yet"}
                        </strong>
                        {i
                          ? "Add a file to start indexing."
                          : "Ask a question in Chat Workspace."}
                      </div>
                    )}
                  </section>
                ))}
              </div>
              <article className="row">
                <Activity />
                Generation{" "}
                <strong>
                  {model === "retrieval" ? "Retrieval only" : model}
                </strong>
                <div className="grow" />
                <button className="link" onClick={() => go(6)}>
                  Settings <ChevronRight />
                </button>
              </article>
            </>
          )}
          {page === 1 && (
            <>
              <button
                className="drop"
                onClick={() => input.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  upload(e.dataTransfer.files);
                }}
              >
                <UploadCloud />
                Drop files here or browse{" "}
                <small>PDF, TXT, Markdown, DOCX</small>
              </button>
              <div className="row">
                <input
                  className="grow"
                  placeholder="Search documents"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                />
                {folders}
                <button onClick={() => rename("collections")}>
                  <Plus />
                  Collection
                </button>
                {folder && (
                  <button
                    title="Delete collection"
                    onClick={() => remove("collections/" + folder)}
                  >
                    <Trash2 />
                  </button>
                )}
              </div>
              <section>
                {!visible.length && (
                  <p>
                    Upload documents or assign them from the document details
                    panel.
                  </p>
                )}
                {visible
                  .filter((d) =>
                    d.name.toLowerCase().includes(filter.toLowerCase()),
                  )
                  .map((d) => (
                    <div key={d.id}>
                      <div className="line">
                        <FileText />
                        <button
                          className="plain grow"
                          onClick={() => inspect(d)}
                        >
                          {d.name}
                        </button>
                        <small>
                          {d.count} chunks · {d.status}{" "}
                          {d.progress < 100 ? d.progress + "%" : ""}
                        </small>
                        <button
                          title="Rename"
                          onClick={() => rename("documents/" + d.id, d.name)}
                        >
                          <Pencil />
                        </button>
                        <button
                          title="Reindex or retry"
                          onClick={() =>
                            change("documents/" + d.id + "/reindex", "POST")
                          }
                        >
                          <RotateCw />
                        </button>
                        <button
                          title="Delete"
                          onClick={() => remove("documents/" + d.id)}
                        >
                          <Trash2 />
                        </button>
                      </div>
                      {d.error && <p className="error">{d.error}</p>}
                    </div>
                  ))}
              </section>
            </>
          )}
          {page === 2 && (
            <div className="workspace">
              <section>
                <button className="primary" onClick={() => open()}>
                  <Plus />
                  New chat
                </button>
                {chats.map((c) => (
                  <div key={c.id} className="line">
                    <button
                      className={"plain grow " + (chat === c.id ? "link" : "")}
                      onClick={() => open(c.id)}
                    >
                      {c.name}
                    </button>
                    <button
                      title="Rename"
                      onClick={() => rename("conversations/" + c.id, c.name)}
                    >
                      <Pencil />
                    </button>
                    <button
                      title="Delete"
                      onClick={() => remove("conversations/" + c.id)}
                    >
                      <Trash2 />
                    </button>
                  </div>
                ))}
              </section>
              <div className="min-w-0">
                <div className="row">
                  <select
                    aria-label="Answering mode"
                    value={answerMode}
                    onChange={(e) => {
                      setAnswerMode(e.target.value);
                      localStorage.answerMode = e.target.value;
                    }}
                  >
                    <option value="conversational">Conversational RAG</option>
                    <option value="strict">Strict Research</option>
                    <option value="general">General AI</option>
                  </select>
                  {chooser}
                  {answerMode !== "general" && (
                    <>
                      {scope}
                      <select
                        aria-label="Method"
                        value={mode}
                        onChange={(e) => setMode(e.target.value)}
                      >
                        {modesList}
                      </select>
                    </>
                  )}
                </div>
                {!messages.length && (
                  <div className="empty">
                    <MessagesSquare />
                    <strong>Start with a question</strong>
                    {answerMode === "general"
                      ? "Chat directly with the model without searching documents."
                      : answerMode === "strict"
                        ? "Only supported document claims are returned."
                        : "Document answers can include clearly labeled general knowledge."}
                  </div>
                )}
                {messages.map((m) => (
                  <Answer
                    key={m.id}
                    m={m}
                    show={(r) => setDrawer(<Source r={r} />)}
                    copy={(value) =>
                      run(() => navigator.clipboard.writeText(value))
                    }
                  />
                ))}
                {messages.length > 0 && (
                  <button
                    onClick={() =>
                      download(
                        "conversation.md",
                        messages
                          .map(
                            (m) =>
                              "## " +
                              m.question +
                              "\n\n" +
                              m.answer +
                              "\n\n" +
                              Object.entries(m.sources as Record<string, Row>)
                                .map(
                                  ([id, r]) =>
                                    id +
                                    " " +
                                    r.name +
                                    " · " +
                                    (r.page
                                      ? "p. " + r.page
                                      : "line " + r.line) +
                                    "\n> " +
                                    r.body,
                                )
                                .join("\n"),
                          )
                          .join("\n\n"),
                      )
                    }
                  >
                    Export Markdown
                  </button>
                )}
                {composer}
                <small>
                  {answerMode === "general"
                    ? "General AI does not consult your library."
                    : "Open a citation to check the original passage. Citation checks cannot guarantee accuracy."}
                </small>
              </div>
            </div>
          )}
          {page === 3 && (
            <>
              <div className="row">
                {scope}
                <label>
                  <input
                    type="checkbox"
                    checked={expand}
                    onChange={(e) => {
                      setExpand(e.target.checked);
                      setComparison({});
                    }}
                  />
                  Expand hybrid queries
                </label>
              </div>
              {composer}
              <div className="grid2">
                {modes.map((m, i) => {
                  const x = comparison[m];
                  return (
                    <section key={m}>
                      <h3>{labels[i]}</h3>
                      <small>
                        {x ? x.timings.total + " ms" : "Awaiting query"}
                      </small>
                      <p>{x?.warning}</p>
                      {x && (
                        <details>
                          <summary>Query diagnostics</summary>
                          <pre>
                            {JSON.stringify(
                              { ...x.diagnostics, timings: x.timings },
                              null,
                              2,
                            )}
                          </pre>
                        </details>
                      )}
                      {x && !x.hits.length && "No matches"}
                      {x?.hits.map((r: Row) => (
                        <article key={r.id}>
                          <strong>
                            #{r.rank} · {r.name}
                          </strong>
                          <small>
                            {r.page ? "Page " + r.page : "Line " + r.line}{" "}
                            {m === "rerank"
                              ? " · Fused #" + r.fused_rank + " → #" + r.rank
                              : ""}
                          </small>
                          <small>
                            {[
                              "bm25",
                              "cosine",
                              "expanded_bm25",
                              "expanded_cosine",
                              "rrf",
                              "adjusted_rrf",
                              "rerank",
                              "adjusted_rerank",
                            ]
                              .filter((k) => k in r)
                              .map((k) => k + " " + r[k].toFixed(4))
                              .join(" · ")}
                          </small>
                          {Object.keys(r.signals || {}).length > 0 && (
                            <small>Signals · {JSON.stringify(r.signals)}</small>
                          )}
                          <pre>{r.body}</pre>
                        </article>
                      ))}
                    </section>
                  );
                })}
              </div>
            </>
          )}
          {page === 4 && (
            <>
              <div className="stats">
                {Object.entries(metrics.summary || {}).map(([k, v]) => (
                  <article key={k}>
                    {k}
                    <b>{String(v ?? "—")}</b>
                  </article>
                ))}
              </div>
              <section>
                <h3>Mean stage latency · ms</h3>
                {metrics.stages?.length ? (
                  <ResponsiveContainer width="100%" height={290}>
                    <BarChart data={metrics.stages}>
                      <XAxis dataKey="stage" fontSize={11} />
                      <YAxis />
                      <Tooltip contentStyle={{ background: "#172026" }} />
                      <Bar dataKey="ms" fill="#5ccbbd" radius={4} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <p>Run a search to measure latency.</p>
                )}
              </section>
              <article>
                Model usage{" "}
                {Object.entries(metrics.models || {}).map(([k, v]) => (
                  <p key={k}>
                    {k} · {String(v)}
                  </p>
                ))}
              </article>
            </>
          )}
          {page === 5 && (
            <>
              <section>
                <h3>Retrieval benchmark</h3>
                <p>
                  Index source files first. Import questions as JSONL here. Only
                  the selected split is scored.
                </p>
                <div className="row">
                  <input
                    type="file"
                    accept=".jsonl"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      setRecords([]);
                      if (file)
                        run(async () => {
                          const rows = (await file.text())
                            .trim()
                            .split(/\r?\n/)
                            .map((line) => JSON.parse(line));
                          setRecords(rows);
                          setSplit(rows[0].split);
                        });
                    }}
                  />
                  <select
                    value={split}
                    onChange={(e) => setSplit(e.target.value)}
                  >
                    {Array.from(new Set(records.map((r) => r.split))).map(
                      (s) => (
                        <option key={s}>{s}</option>
                      ),
                    )}
                  </select>
                  <select
                    value={benchmark}
                    onChange={(e) => setBenchmark(e.target.value)}
                  >
                    <option value="all">All methods</option>
                    {modesList}
                  </select>
                  <button
                    disabled={!records.length || !!busy}
                    className="primary"
                    onClick={() =>
                      run(async () => {
                        await api("evaluation/run", "POST", {
                          records,
                          split,
                          mode: benchmark,
                        });
                        setRuns(await api("evaluation/results"));
                      }, "Benchmark running…")
                    }
                  >
                    Run benchmark
                  </button>
                </div>
              </section>
              {!runs.length && <p>No runs recorded.</p>}
              {runs.map((r) => (
                <article key={r.id}>
                  <h3>
                    {r.split} · {r.created} UTC
                  </h3>
                  <small>
                    {r.count} questions · {r.dataset}
                  </small>
                  {Object.entries(r.summary as Record<string, Row>).map(
                    ([m, x]) => (
                      <div key={m} className="line">
                        <strong>{m}</strong>
                        <small>
                          {Object.entries(x)
                            .map(([k, v]) => k + " " + (v ?? "—"))
                            .join(" · ")}
                        </small>
                      </div>
                    ),
                  )}
                  <div className="row">
                    <button
                      onClick={() =>
                        download("results.json", JSON.stringify(r, null, 2))
                      }
                    >
                      JSON
                    </button>
                    <button onClick={() => download("results.csv", r.csv)}>
                      CSV
                    </button>
                  </div>
                  <details>
                    <summary>Failed questions</summary>
                    {r.results
                      .filter((x: Row) => x.failed)
                      .map((x: Row, i: number) => (
                        <p key={i}>
                          {x.mode} · {x.question} · {x.failed}
                        </p>
                      ))}
                  </details>
                </article>
              ))}
            </>
          )}
          {page === 6 && (
            <>
              <section>
                <h3>Generation & privacy</h3>
                <p>
                  Ollama{" "}
                  {models.ollama?.length ? "connected" : "unavailable or empty"}{" "}
                  · Groq {models.groq_health || "checking"}
                </p>
                <div className="row">
                  {chooser}
                  <button onClick={() => run(() => refresh(true))}>
                    <RotateCw />
                    Refresh services
                  </button>
                </div>
                <p>
                  Groq requires CLOUD_PROCESSING_ENABLED=true and confirmation
                  before each cloud request. Choose retrieval only to disable
                  generation.
                </p>
                <label>
                  <input
                    type="checkbox"
                    checked={light}
                    onChange={(e) => setLight(e.target.checked)}
                  />
                  Light theme
                </label>
              </section>
              <section>
                <h3>Index & retrieval</h3>
                <p>
                  Chunk changes exclude incompatible documents until you reindex
                  them in the library.
                </p>
                <div className="grid2">
                  {Object.entries(settings).map(([k, v]) => (
                    <label key={k}>
                      {k.replaceAll("_", " ")}
                      <input
                        type="number"
                        value={v}
                        onChange={(e) =>
                          setSettings({
                            ...settings,
                            [k]: Number(e.target.value),
                          })
                        }
                      />
                    </label>
                  ))}
                </div>
                <button
                  className="primary"
                  onClick={() =>
                    run(async () => {
                      setSettings(await api("settings", "PATCH", settings));
                      setComparison({});
                      go(1);
                    })
                  }
                >
                  <Check />
                  Save settings
                </button>
              </section>
            </>
          )}
        </div>
      </main>
      {drawer && (
        <div className="shade" onClick={() => setDrawer(null)}>
          <div className="drawer" onClick={(e) => e.stopPropagation()}>
            <button aria-label="Close" onClick={() => setDrawer(null)}>
              <X />
            </button>
            {drawer}
          </div>
        </div>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
