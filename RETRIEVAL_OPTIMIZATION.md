# LUMEN retrieval optimization

**Recommendation — keep ordinary Hybrid as the default.** It combines exact and semantic retrieval without paying for cross-encoder inference on every query. Use reranking selectively when there are many plausible semantic matches. No text generation was used in this benchmark.

## What failed

The supplied twenty prompts are development data. They reuse the same ten source records across all four sizes. I read the original snapshots in `~/lumen-scale-zutz0n9m/{10,100}/evaluation/benchmarks/` and `~/lumen-scale-18w7lf6_/{500,1000}/evaluation/benchmarks/`. The saved files record the first five passages but omit internal candidate scores. I regenerated the fixtures with seed 742, checked source bytes and labels against those directories, then captured intermediate ranks and scores with the original implementation. The historical 1,000-document medians were 73.97, 78.30, 83.97 and 153.11 ms in BM25, vector, Hybrid and reranked order. These observations are distinct from the paired timings below.

[Candidate traces](evaluation/retrieval/ranked-passages.json) include full chunk IDs, filenames, text, original retrieval ranks, fusion and cross-encoder scores for every reranked candidate in the four diagnostic questions at 500 and 1,000 documents. IDs below are prefixes. Unless labelled otherwise, the ranks and scores refer to the original 1,000-document run reproduced here. Ranks start at one.

| Question | Correct ID | BM25 rank | Vector rank | Hybrid rank | Reranked rank | 500-doc reranked rank |
|---|---|---:|---:|---:|---:|---:|
| Weekday shipping cutoff | 34595ec8 | 1 | 1 | 1 | 9 | 8 |
| Disposal of spare copies | 9b4c153f | 1 | 7 | 2 | 6 | 7 |
| Exchange unused voucher | 6b34261b | 1 | 8 | 1 | 12 | 10 |
| Coupon validity | 6b34261b | outside 20 | 6 | 12 | 1 | 1 |

| 1,000-doc target | BM25 | Cosine | RRF | Cross-encoder | Incorrect winner and cross-encoder score |
|---|---:|---:|---:|---:|---|
| Weekday shipping cutoff | 11.404 | .77056 | .03279 | 4.685 | 3a8cbfa8 · 5.377 |
| Disposal of spare copies | 5.162 | .68931 | .03132 | 5.022 | 254b91d3 · 5.198 |
| Exchange unused voucher | 9.424 | .75998 | .03110 | 7.131 | 2e4a6326 · 7.292 |
| Coupon validity | 2.856 outside shortlist | .70635 | .01515 | 7.016 | Correct candidate won |

- **Shipping** — The right location's record says “Outbound freight” and 16:35. A different branch says “Weekday shipping” and 15:13. Both retrievers ranked the correct location first. The final ordering favoured the partial name with matching vocabulary.
- **Copies** — The original gives 11 weeks. A longer branch name with the same wording gives 977 weeks. Classifying “paper” as a document intent had zero boost and no expansion. Hybrid still ranked the target second. The cross-encoder favoured the branch.
- **Exchange** — The target and competing branches shared virtually all voucher wording but had different booth codes. The original location led BM25 and fusion. A 0.161 cross-encoder advantage selected the wrong branch.
- **Validity** — “Rail coupon valid” had no literal match to “Train vouchers expire”. The query terms “is” and “a” had IDFs of 2.304 and 0.920. Together they gave unrelated orchard records 3.099, above the location's 2.856. There were 99 strictly higher scores. The vector list rescued the target but fusion left it at 12. Removing the two function words put it first lexically. The cross-encoder independently rescued this query.

For the three recurring failures the correct passage reached the 15-candidate reranker. All three finished first after the change at both 500 and 1,000 documents. Structural boosts were zero and no query variant was used. The top-five cutoff exposed losses already present in the ordering. These traces show entity confusion and a separate lexical mismatch. They provide no evidence of identifier splitting, generation failure or downstream prompt truncation. No fixed prompt contains a standalone “it”. The pronoun fix is covered by separate regression cases.

## Selected changes and alternatives

- Load the ordered, active document/version pairs with one SQLite JSON table join. The query plan uses the existing `chunk_doc(doc,version)` index. Read membership only for a collection selection. Active names, signatures and versions are re-read on every search.
- Reuse one BM25Plus statistics object for the identical ordered sequence of chunk IDs and stored term strings. A changed scope, order, version ID or term matrix cannot reuse a mismatched score mapping. There is no cached query result or mutable passage dictionary. The last statistics object remains resident until replacement or process exit.
- Skip acronym scans where no opening parenthesis exists. Skip structural analysis for intents with no applicable structural signals. Preserve the existing identifier tokenizer, including embedded punctuation.
- In English interrogatives, skip a narrow set of auxiliary verbs and articles when other matching terms exist. Preserve uppercase acronyms. Add one bonus for a contiguous title-case name, equal to the least IDF of its constituent terms. This is an adjusted BM25Plus ranking. The raw cosine-only mode is unchanged.
- Preserve the top lexical candidate in first place only if it is among the first two Hybrid results and contains a whole query name or identifier. Other candidates keep their cross-encoder ordering. Diagnostics identify the protected ID and keep the model's own scores. No benchmark terms, filenames, synonyms or answers enter the production rules.
- Exclude impersonal constructions such as “How long does it take to register a boat?” from the history trigger while retaining “How long does it take?” as a follow-up. Only history detection sees the stripped text.

On 1,000 development documents, function-word filtering alone brought BM25 and Hybrid Recall@5 to 1.00, while reranked recall stayed at .85. Replaying a second equal-weight reciprocal rank fusion of Hybrid and cross-encoder ranks (k=60) gave .95 recall and .881 MRR. Requiring the lexical winner also to be Hybrid number one missed the rank-two case. Unconditional protection of the top lexical match within the first two Hybrid results reduced recall to .95 on 100 documents. The literal name check and phrase bonus addressed that problem. These comparisons informed selection on development data only.

A cross-domain check on the existing 27 answerable public-paper development prompts showed BM25 Recall@5 changing from .630 to .667, Hybrid staying at .611, and reranked recall changing from .685 to .722. Hybrid moved one masking-rate answer from rank one to two, lowering MRR from .512 to .496. Reranked MRR rose from .543 to .595. These are development observations and no paper labels were changed.

## Paired measurements

Each pair is baseline → optimized. The same fixture and persisted vector index were reopened in separate processes. The first complete pass through each method warmed it up. Results use three further passes, 60 timed searches per method at each fixed size and 180 per method on the independent set. Quality was identical across repeated passes within each configuration. Repetitions measure runtime variation and do not increase the number of distinct questions.

| Docs | Method | Recall@5 | Hit@1 | MRR | NDCG@5 | Median ms | P95 ms | First ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | bm25 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.14 → 0.37 | 1.26 → 0.52 | 4.59 → 2.30 |
| 10 | vector | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 9.91 → 8.94 | 10.66 → 9.47 | 18.50 → 17.01 |
| 10 | hybrid | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 10.12 → 9.15 | 18.37 → 17.84 | 10.31 → 9.37 |
| 10 | rerank | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 51.31 → 53.87 | 58.95 → 59.29 | 86.01 → 85.02 |
| 100 | bm25 | 0.900 → 1.000 | 0.900 → 1.000 | 0.912 → 1.000 | 0.900 → 1.000 | 8.35 → 1.14 | 9.04 → 1.95 | 14.36 → 3.43 |
| 100 | vector | 1.000 → 1.000 | 0.900 → 0.900 | 0.950 → 0.950 | 0.963 → 0.963 | 16.85 → 10.06 | 17.71 → 11.37 | 26.49 → 20.56 |
| 100 | hybrid | 1.000 → 1.000 | 0.950 → 1.000 | 0.967 → 1.000 | 0.975 → 1.000 | 17.74 → 10.32 | 27.02 → 19.74 | 17.56 → 10.71 |
| 100 | rerank | 1.000 → 1.000 | 0.850 → 1.000 | 0.887 → 1.000 | 0.914 → 1.000 | 80.50 → 76.70 | 89.78 → 83.43 | 113.09 → 106.67 |
| 500 | bm25 | 0.950 → 1.000 | 0.950 → 1.000 | 0.950 → 1.000 | 0.950 → 1.000 | 39.23 → 4.46 | 42.85 → 8.69 | 43.31 → 9.36 |
| 500 | vector | 1.000 → 1.000 | 0.850 → 0.850 | 0.892 → 0.892 | 0.918 → 0.918 | 46.35 → 13.90 | 49.68 → 18.68 | 74.40 → 41.31 |
| 500 | hybrid | 0.950 → 1.000 | 0.950 → 1.000 | 0.956 → 1.000 | 0.950 → 1.000 | 49.25 → 14.86 | 63.09 → 27.90 | 49.56 → 15.58 |
| 500 | rerank | 0.850 → 1.000 | 0.850 → 1.000 | 0.868 → 1.000 | 0.850 → 1.000 | 117.01 → 81.10 | 126.56 → 88.94 | 136.66 → 99.35 |
| 1000 | bm25 | 0.950 → 1.000 | 0.950 → 1.000 | 0.950 → 1.000 | 0.950 → 1.000 | 78.86 → 8.84 | 84.18 → 16.94 | 85.75 → 17.95 |
| 1000 | vector | 0.850 → 0.850 | 0.850 → 0.850 | 0.872 → 0.872 | 0.850 → 0.850 | 84.36 → 18.86 | 89.83 → 27.15 | 92.91 → 26.72 |
| 1000 | hybrid | 0.950 → 1.000 | 0.900 → 0.950 | 0.929 → 0.975 | 0.932 → 0.982 | 90.28 → 20.39 | 112.42 → 38.93 | 89.06 → 19.84 |
| 1000 | rerank | 0.850 → 1.000 | 0.850 → 1.000 | 0.868 → 1.000 | 0.850 → 1.000 | 157.05 → 80.61 | 172.17 → 94.63 | 175.37 → 106.90 |
| independent | bm25 | 0.960 → 0.960 | 0.920 → 0.920 | 0.937 → 0.940 | 0.938 → 0.941 | 75.46 → 9.11 | 78.08 → 12.71 | 89.52 → 15.01 |
| independent | vector | 0.880 → 0.880 | 0.920 → 0.920 | 0.923 → 0.923 | 0.900 → 0.900 | 83.92 → 19.21 | 87.06 → 23.29 | 89.12 → 32.49 |
| independent | hybrid | 0.920 → 0.920 | 0.900 → 0.900 | 0.923 → 0.918 | 0.903 → 0.898 | 87.12 → 20.20 | 99.26 → 24.52 | 86.93 → 20.86 |
| independent | rerank | 0.990 → 0.990 | 0.980 → 0.980 | 0.990 → 0.990 | 0.991 → 0.991 | 134.88 → 65.99 | 152.70 → 83.31 | 158.97 → 96.54 |

First is the first search for that mode in milliseconds. The models used for encoding and the vector store were opened before measurement. BM25, vector, Hybrid and reranked searches ran in sequence, sharing their process caches. First reranking includes lazy cross-encoder load. These observations measure first use within a process. The machine was already warm. Warm median and P95 include retrieval and exclude ingestion, evaluation scoring, HTTP, generation and writing reports. NDCG@5 follows the existing evaluator's single-label convention. MRR scans the returned list, up to 20 lexical/vector or 15 fused results.

### Peak resident memory

| Fixture | Baseline MiB | Optimized MiB |
|---|---:|---:|
| 10 | 626.8 | 628.5 |
| 100 | 644.2 | 643.7 |
| 500 | 653.8 | 652.3 |
| 1000 | 656.6 | 653.6 |
| independent | 671.1 | 668.4 |

Linux process high-water RSS covers the four methods together, including loaded models and benchmark bookkeeping. It cannot attribute memory to a single stage. [Machine-readable measurements](evaluation/retrieval/measurements.json) contain corpus and question hashes, quality metrics, stage medians and each warm pass median.

### Stage timings

Warm stage medians on 1,000 development documents, in milliseconds except for the SQL count.

| Stage | BM25 | Vector | Hybrid | Rerank |
|---|---:|---:|---:|---:|
| Chunk SQL statements | 1000 → 1 | 1000 → 1 | 1000 → 1 | 1000 → 1 |
| SQLite chunks and assembly | 64.815 → 4.19 | 65.205 → 4.956 | 65.428 → 4.651 | 65.648 → 5.113 |
| Metadata and scope | 3.423 → 3.09 | 3.646 → 3.662 | 3.594 → 3.575 | 3.754 → 3.827 |
| Query planning and signals | 5.277 → 0.225 | 5.293 → 0.278 | 5.287 → 0.251 | 5.373 → 0.27 |
| BM25 construction within lexical time | 2.858 → 0 | 0 | 2.932 → 0 | 3.035 → 0 |
| Total lexical | 4.611 → 1.091 | 0 | 5.331 → 1.68 | 5.491 → 1.681 |
| Embedding | 0 | 7.454 → 7.529 | 7.568 → 7.598 | 7.618 → 7.67 |
| Chroma query | 0 | 1.834 → 1.845 | 1.869 → 1.891 | 1.984 → 1.842 |
| Fusion | 0.027 → 0.023 | 0.049 → 0.055 | 0.055 → 0.066 | 0.057 → 0.068 |
| Cross-encoder and ordering | 0 | 0 | 0 | 65.191 → 57.169 |
| Expansion | 0 | 0 | 0 | 0 |

The shared bottleneck was reading chunks one document at a time, including for vector search. Loading includes SQL, decoding and row assembly after metadata filtering. Metadata includes the active-document query and Python scope checks. Construction is nested inside lexical time and disappears on a warm cache hit. Zero denotes no work or a median below measurement precision. Stage medians should not be added. The query planner and lexical scorer still walk the selected corpus. Alternating scopes can evict the single cached index. SQLite must support JSON table functions. No schema changes or reindexing are required.

At 10 documents, reranked median latency increased from 51.31 to 53.87 ms with no quality change. The cross-encoder dominates reranked latency. These measurements cover serial queries on short records with a warm filesystem and local models. Longer chunks, concurrent searches, frequent updates and larger libraries may have different memory and latency profiles. RSS differences of a few MiB are too small to establish a memory improvement.

## Independent evaluation

The [frozen generator](scripts/retrieval_holdout.py) uses entirely new entities, templates, subject matter and source wording. It was hashed before tuning. [Candidate hashes](evaluation/retrieval/frozen.sha256) were recorded before running independent retrieval. The 1,000 documents contain 40 targets and 960 related distractors. There are 40 single-source questions, ten two-source questions and ten absent facts. Only documents enter the index. All positive labels were checked against exact source lines. The 50 positive questions contribute to retrieval quality. The ten negatives contribute to timings. They cannot measure answer abstention without a generator.

[Per-question ranks](evaluation/retrieval/independent-ranks.json) show no change to Hit@1 or Recall@5 for any individual question. Two semantic questions changed rank. BM25 improved the violin moisture question from third to second. Hybrid moved the royal staff question from second to fourth. That cost .005 MRR and .005 NDCG@5 on Hybrid. The development gains in recall did not repeat on the independent set. I retained the bounded lexical adjustment for its development recall gain and unchanged independent top-five and first-place coverage. A name match can still prefer a related entity and can override a better semantic result.

| Category | BM25 Recall@5 | Vector | Hybrid | Reranked |
|---|---:|---:|---:|---:|
| Identifiers | 1.000 | .833 | .917 | 1.000 |
| Similar names | 1.000 | .900 | .950 | 1.000 |
| Semantic paraphrases | .750 | 1.000 | .875 | 1.000 |
| Two sources | 1.000 | .800 | .900 | .950 |

Both versions retrieved candidates for all ten missing facts in every mode. A retrieved candidate alone establishes no support. NDCG@5 covers the 40 single-source positives only. Hit@1 and MRR credit the first matching source, while Recall@5 counts each labelled source. Reranking led on independent recall but took over three times the median Hybrid latency. BM25 was fastest but missed two of eight semantic cases. This small synthetic sample and the public-paper results support keeping ordinary Hybrid as the general default.

## Verification and reproduction

`make test` passed with 138 backend tests including 11 new cases, Ruff and the frontend TypeScript check. Starlette emitted one test-client deprecation warning. Ruff also passed on the two new benchmark scripts. The existing offline development regression gate passed with one BM25 miss on the sample cooling question (Recall@5 .857). The other modes reached 1.000. All four reached 1.000 Recall@5 on the existing eight-question held-out split. Both checks ran against isolated evaluation data with generation disabled.

The runtime changes are confined to `backend/app/retrieve.py`, `ranking.py`, `intent.py` and the retrieval history check in `main.py`. The new offline cases in `backend/tests/test_retrieval_optimization.py` cover identifiers, phrases, function words, rerank consensus, follow-ups, cache order and invalidation, collection membership, stale signatures, deletion and version swaps. Historical benchmark files passed checksum verification. No provider, summarisation or UI changes were made in this pass.

To repeat the paired measurements from the repository root, use the installed backend environment and cached models. The exact baseline was a copy of the working tree immediately before this pass, including existing local edits. If that local copy is unavailable, the commands use commit `7584dc5` as a clean reference, which can differ from the measured baseline. The driver writes a report, query timings and full traces under a fresh temporary path for each fixture and label.

```bash
set -e
sha256sum -c evaluation/retrieval/frozen.sha256
export GROQ_API_KEY='' CLOUD_PROCESSING_ENABLED=false FINAL_CONTEXT_K=5
base="$PWD/.cache/opt/original"
if [ ! -d "$base/backend/app" ]; then
  base=$(mktemp -d)
  git archive 7584dc5 backend/app | tar -x -C "$base"
  mkdir -p "$base/data"
  ln -s "$PWD/data/models" "$base/data/models"
fi
runs=$(mktemp -d)
echo "$runs"
py="$PWD/backend/.venv/bin/python"
for n in independent 1000 500 100 10; do
  PYTHONPATH="$base/backend" "$py" scripts/retrieval_profile.py "$runs" "$n" prep --prepare
  PYTHONPATH="$base/backend" "$py" scripts/retrieval_profile.py "$runs" "$n" baseline
  PYTHONPATH="$PWD/backend" "$py" scripts/retrieval_profile.py "$runs" "$n" optimized
done
```
