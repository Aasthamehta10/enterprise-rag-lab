# Design decisions

## D1: Embedding model, BAAI/bge-small-en-v1.5 (local)
- Free, no rate limits, documents stay on the laptop
- Small enough to embed about 29k chunks on a CPU
- Trade-off: slower to embed than an API, and weaker than large models.
  Revisit if retrieval recall is poor.

## D2: Vector store, Chroma (persistent, local)
- Simple setup, stores vectors, text, and metadata together
- Cosine similarity with normalized embeddings
- Trade-off: not built for millions of documents, which is fine for this slice.

## D3: Chunking, about 1,200 characters, 150 overlap, cut at line breaks
- Median document is about 7,300 characters, so most need splitting
- Title and document ID travel with each chunk for citations (G1)
- Trade-off: fixed size can split a section in two. Chunk size is a parameter
  we can tune and report on.

## D4: Junk filtering, drop documents under 100 characters
- One such document in the slice, and it is not a gold document