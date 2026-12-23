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

## D5: LLM, openai/gpt-oss-120b via the Groq free tier
- Used for both answer generation and grading, so all experiments use the same model
- Free to use and fast to set up. The cost is rate limits, so the evaluation script
  waits and retries, and saves results after every question
- Trade-off: the same model grades its own answers and can be lenient. I read a sample
  of graded answers by hand to check the verdicts.
- Early models I tried and rejected: safety classifier models (they cannot chat)

## D6: Evaluation design
- Each question is answered, then graded as correct, partial or incorrect against the
  gold answer; "not found" questions are graded by whether the system declines to answer
- Results are saved per question so a run can be stopped and resumed
- Retrieval is also tracked separately (did the correct document reach the model?),
  so a failure can be traced to search or to answer writing