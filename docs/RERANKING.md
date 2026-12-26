# Cross-encoder

The first stage can precompute a vector for every document. A cross-encoder instead runs the question and passage together. Self-attention allows question tokens to interact with passage tokens before the classification head produces a relevance score. In simplified form the head computes s = wᵀh + b on the joint representation. The library may apply a monotone activation. Neither raw nor transformed scores establish truth or a calibrated probability.

Suppose fused ranks A, B have joint scores 0.2, 0.8. Sorting descending promotes B to first. The Playground shows the old and new ranks. Only the shortlist is rescored. A passage missed by both first-stage searches cannot be recovered here.

CPU cost grows with pair count and sequence length. The measured development set showed no recall gain over hybrid. Recheck with domain-specific hard negatives before enabling it for every query. Interactive errors return a warning and hybrid order. Strict evaluation fails on a model error.
