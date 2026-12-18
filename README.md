# Enterprise RAG Lab

A search-and-answer system for company-internal documents, built and tested
on the [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench) dataset.

## What this project does
- Splits company documents into small pieces and indexes them by meaning
- Finds the pieces most relevant to a question
- Measures how often the correct document is found, using a benchmark with known answers

## Current status
- Done: data slice (132 questions, 3,797 documents), chunking, vector index, baseline retrieval scores
- Baseline result: the correct document appears in the top 5 results for 70% of questions
- Next: generate cited answers, improve retrieval on hard question types, re-measure

## Project documents
- `docs/spec.md`: requirements and scope
- `docs/decisions.md`: why each tool was chosen
- `docs/results.md`: measured results