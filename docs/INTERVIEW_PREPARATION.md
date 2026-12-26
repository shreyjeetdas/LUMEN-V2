# Questions to defend

**Why combine searches?** Exact codes and paraphrases need different signals. Demonstrate OR-492 and then “Why are samples kept cold?” using the Playground. Inspect candidate ranks before reasoning about fusion.

**Where can the answer fail?** Missing extraction, boundaries, candidate recall, reranking, context omission, model reasoning and citation checks are separate failure points. Trace an example through chunk inspection, scores, timings and quotes.

**Why keep SQLite and Chroma?** SQLite owns publication and referential integrity. Chroma provides persistent similarity search. Index first and publish second, then reconcile after crashes. Explain why this is recoverable without a shared atomic transaction.

**Does a high score mean the claim is true?** No. A ranking score indicates ordering preference. A passage saying “not 47” contains 47. Quote and numerical matching cannot prove entailment.

**Does reranking help?** Check metrics and latency together. In the synthetic development run hybrid was already at the recall ceiling. A larger, less redundant benchmark with competing near-matches is needed.

**What would break at scale?** Rebuilding BM25, scanning eligible rows, serial inference and storing full snapshots. Profile first. A multi-user design also needs authentication, access controls at retrieval time, isolated storage, rate limits and deletion policies.
