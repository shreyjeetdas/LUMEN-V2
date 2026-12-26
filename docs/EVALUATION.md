# Evaluation protocol

Run `make eval` in the project root. A new temporary SQLite database, document directory and Chroma index receive only the ten files under evaluation/sources. The benchmark reads evaluation/datasets/starter.jsonl separately. Keep labels and questions out of uploads. The dashboard runs against the current eligible library. Use the same documents and settings for comparisons.

Each line is a JSON object, for example

```json
{"id":"q1","split":"dev","category":"numeric","question":"How long does the backup cell last?","expected":"36 hours","evidence":[{"file":"atlas.md","line":3,"text":"The backup cell lasts 36 hours."}]}
```

Use an empty evidence array for an unanswerable case. Fields file, line and text are individually optional. Include at least one. Text matching collapses whitespace. File must match the original filename or display name. Lines are one-based in the extracted page. With repeated lines supply text too. This format follows the requested starter record fields. No external starter files were available to test additional variants.

See the [final measurements and reviewed answers](../evaluation/benchmarks/README.md) for the fixed Groq acceptance fixture and offline replay protocol.

## Public papers

Follow the [five-paper protocol](../evaluation/real-papers/README.md). The same evaluator accepts a one-based PDF `page` in each reference. Page, filename and normalized passage anchor must match a single indexed chunk. The CLI validates the hashes before import and checks all references before scoring. Real-paper reports retain chunk coordinates instead of reproducing the top passages. Use the pinned PDF to inspect them. Context coverage is labelled recall in the first FINAL_CONTEXT_K results before generation formatting. It measures available support and does not test model use.

## Definitions

Each method sees the same split. A passage earns binary gain when it covers a previously unseen label. Duplicate labels are consolidated. Recall counts all distinct labels recovered. Precision credits at most one new relevant hit per rank. This intentionally discounts overlapping windows.

- Hit@k is one if any relevant hit occurs through rank k, zero otherwise.
- Recall@5 divides recovered labels by all relevant labels. Precision@5 divides useful passages by five, treating unfilled slots as misses.
- MRR uses all candidates returned by the configured method. MRR@5 averages reciprocal first relevant ranks, with zero for misses. A first hit at rank 2 gives 0.5.
- DCG@5 sums gain divided by log₂(rank + 1). Divide by the ideal DCG for NDCG. With one relevant label at rank 2 the result is 1/log₂(3) ≈ 0.631. We report this only on single-label questions because multi-label ideal passage packing is ambiguous.
- Two distinct labels found at ranks 2 and 4 give Hit@1 = 0, Hit@5 = 1, recall = 1 and precision = 0.4. Unanswerable cases are excluded from these retrieval averages. Latency includes them. NumPy estimates percentiles from elapsed milliseconds including cold starts where encountered.
- Optional local generation measures reference validity (valid references / supplied references) and coverage (claims with a valid reference / parsed claims), counting parseable attempts including corrections. A valid reference passes ID, quote and number checks. Abstention precision is correct refusals / refusals. Recall is correct refusals / unanswerables. Undefined ratios remain null. Provider errors interrupt this benchmark. No cloud credentials are needed.

## Comparisons

```bash
CHUNK_SIZE=128 CHUNK_OVERLAP=20 make eval
SPLIT=heldout make eval
cd backend
.venv/bin/python -m app.evaluate --check
MODE=hybrid .venv/bin/python -m app.evaluate --generate
```

CLI runs overwrite the latest results.json, results.csv and benchmark_report.md. Save copies before changing settings. Dashboard runs persist separately in SQLite. Compare development variants first. The held-out questions share source material and categories with development, so generalization is uncertain. The checked-in baseline is a measured development run. CI refuses configuration, corpus or dataset mismatch and fails on any tracked decrease exceeding REGRESSION_THRESHOLD (absolute, default 0.05). It never rewrites baseline.json.

## Human review

For each generated row read the question, expected label, returned passages and answer. Mark correctness as correct, partial, incorrect or appropriate refusal. Independently check every claim for support, contradiction or missing evidence. Verify units, scope, dates, conflicts and instruction resistance. Record reviewer, run ID, case ID, verdicts and notes. A quote match alone does not establish faithfulness. Do not infer answer accuracy from retrieval metrics.
