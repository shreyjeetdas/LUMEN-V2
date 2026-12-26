# LUMEN implementation
Work in order, testing each step before moving on. Use an isolated CPU environment and one local process with SQLite as the source of truth.
1. Resolve Python and Node dependencies and pin versions.
2. Validate settings and create versioned database.
3. Extract four document formats safely.
4. Split with model offsets.
5. Encode normalized batches.
6. Persist and filter cosine vectors.
7. Tokenize and rank lexical matches.
8. Fuse by rank.
9. Rescore joint input pairs.
10. Connect explicit generation providers.
11. Validate structured claims and evidence.
12. Serve local API and durable work queue.
13. Build seven React views.
14. Measure retrieval on isolated labelled data.
15. Instrument requests and aggregate timings.
16. Exercise unit, integration and browser tests.
17. Verify startup, persistence and benchmarks.
18. Document usage, assumptions and acceptance evidence.
