from functools import lru_cache

from .config import ROOT, cfg
from .db import lock


def location(name, revision):
    path = ROOT / "data/models" / revision
    if not (path / "model.safetensors").exists():
        raise RuntimeError(f"Missing {name}. Run make models")
    return str(path)


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        location(cfg.embedding_model, cfg.embedding_revision),
        device="cpu",
        local_files_only=True,
    )


def encode(texts):
    with lock:
        m = encoder()
        if any(
            len(t) > m.max_seq_length
            for t in m.tokenizer(texts, verbose=False)["input_ids"]
        ):
            raise ValueError(
                f"Text exceeds {m.max_seq_length} embedding tokens. Shorten query or chunks."
            )
        return m.encode(
            texts,
            batch_size=cfg.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(
        location(cfg.reranker_model, cfg.reranker_revision),
        device="cpu",
        local_files_only=True,
    )


def rerank(q, hits):
    scores = reranker().predict(
        [(q, r["body"]) for r in hits],
        batch_size=cfg.batch_size,
        show_progress_bar=False,
    )
    return sorted(
        [dict(r, rerank=float(s)) for r, s in zip(hits, scores)],
        key=lambda r: (-r["rerank"], r["id"]),
    )
