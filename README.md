# Enterprise RAG Lab

A search-and-answer system for company-internal documents, built spec-first and
evaluated on [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench),
a benchmark with 500 questions, gold answers, and known correct documents.

## What this project does
- Splits company documents into small chunks and indexes them by meaning (embeddings)
- Finds the chunks most relevant to a question and has an LLM write a cited answer
- Measures quality against the benchmark's gold answers, by question category
- Diagnoses failures and tests targeted improvements, with before/after numbers

## Current status
- Done: data slice, chunking, vector index, baseline retrieval scores, working
  answer pipeline, first error analyses
- Baseline retrieval: a correct document is in the top 5 results for 70% of questions
  (112 questions; weakest on semantic questions at 24%)
- Finding: finding the right document is not the same as finding the right part of it.
  One answer was incomplete because the chunks with the missing items ranked below
  the top 6.
- Next: automatic answer grading, then experiments on retrieval depth, "not found"
  handling, and conflict detection

## Scope and honest limits
- Slice: 132 questions (Confluence and Google Drive sources, plus all "not found"
  questions), 3,797 documents (190 correct plus sampled distractors)
- The full benchmark has about 512k documents, so this test is easier than the real
  one and the scores are not comparable to the leaderboard
- Several question categories have very few questions in the slice, so their
  results are case studies

## Tech
Python, sentence-transformers (bge-small-en-v1.5), Chroma, Groq API (LLM),
Hugging Face datasets. LangGraph is planned for the improvement step.

## Project layout
- `src/chunking.py`: document chunking
- `src/build_index.py`: builds the vector index
- `src/rag.py`: retrieval and answer generation
- `eval/`: data preparation and evaluation scripts
- `docs/spec.md`: requirements, goals, and scope
- `docs/decisions.md`: design decisions and trade-offs
- `docs/results.md`: measured results and error analysis

## Running it
1. `python -m venv .venv`, activate it, then `pip install -r requirements.txt`
2. Create a `.env` file with `HF_TOKEN`, `GROQ_API_KEY`, and `GROQ_MODEL`
3. `python eval\build_slice.py` (downloads about 1.4 GB once and builds the slice)
4. `python -m src.build_index` (embeds about 29k chunks, slow on CPU)
5. `python eval\retrieval_check.py` for retrieval scores
6. `python -m src.try_one` to answer one question