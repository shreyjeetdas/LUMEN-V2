# Reciprocal rank fusion

For each chunk ID, add 1 / (k + one-based rank) for each list in which the chunk occurs. A missing chunk contributes zero. At k = 60 a passage at ranks 2 and 3 gets 1/62 + 1/63 ≈ 0.032. A passage at rank 1 in only one list gets 1/61 ≈ 0.0164. Agreement can beat a single high rank.

The constant softens differences between neighboring ranks. Lower values put more emphasis on first place. Ties use chunk IDs. Individual ranks, raw BM25 scores and cosine similarities stay available to inspect. Their scales differ, so adding them directly would be hard to justify. Hybrid keeps at most rerank_top_k candidates before final selection.
