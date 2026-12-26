# Embeddings and cosine retrieval

MiniLM maps a sequence into 384 real numbers. Sentence Transformers applies its trained pooling configuration, and LUMEN requests L2 normalization. Cosine similarity is the dot product divided by the product of the two vector lengths.

    cos(x,y) = Σ xᵢ yᵢ / (√Σ xᵢ² × √Σ yᵢ²)

For unit vectors (1,0) and (0.8,0.6), similarity is 0.8. Chroma returns cosine distance 0.2. The code subtracts distance from one and sorts high to low. Approximate nearest neighbor search can miss the true best match.

The pinned model accepts 256 tokens including special tokens. WordPiece offset mappings let the splitter return slices of cleaned source rather than decoded approximations. At 200 tokens and 30 overlap, an uninterrupted stream advances by about 170 tokens. Section and page breaks reset overlap. The encoder checks exact token counts again and rejects overflow. See test_model_limits.

Keep the model revision, pooling files and tokenizer together. Changing dimensions, tokenization or training weights changes the meaning of a coordinate. Active filtering and a per-revision Chroma namespace prevent comparisons across incompatible embeddings.
