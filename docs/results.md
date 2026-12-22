# Results

All numbers come from the 132-question slice (Confluence + Google Drive questions
plus the "not found" questions) and a corpus of 3,797 documents. Distractors are
Confluence/Drive only, so this test is easier than the full 512k-document corpus
and the numbers are not comparable to the public leaderboard.

## Baseline retrieval
Setup: bge-small-en-v1.5 embeddings, 1,200-character chunks with 150 overlap,
Chroma, cosine similarity. A question counts as a hit if a correct document appears
among the top-k distinct documents.

| Category | n | hit@5 | recall@5 | hit@10 | recall@10 |
|---|---|---|---|---|---|
| basic | 43 | 0.86 | 0.86 | 0.91 | 0.91 |
| completeness | 12 | 0.58 | 0.31 | 0.67 | 0.35 |
| conflicting_info | 6 | 1.00 | 1.00 | 1.00 | 1.00 |
| constrained | 12 | 1.00 | 0.92 | 1.00 | 0.92 |
| intra_document_reasoning | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| miscellaneous | 6 | 1.00 | 1.00 | 1.00 | 1.00 |
| project_related | 2 | 0.50 | 0.50 | 1.00 | 0.62 |
| semantic | 29 | 0.24 | 0.24 | 0.34 | 0.34 |
| **ALL** | 112 | 0.70 | 0.66 | 0.76 | 0.71 |

Notes:
- The 20 "not found" questions have no correct document, so they are excluded here.
- Categories with 2 to 6 questions are anecdotal, not statistics.

## Error analysis 1: semantic questions
In six failed semantic questions, search returned documents on the right topic but
not the right document. The corpus contains many near-duplicate notes, PRDs and
playbooks, and the questions use abstract wording (for example "compressed model
variant" for a document about quantization). Two failures had the correct
document at rank 10 to 12 (a ranking problem). In the other four it was not in the
top ~15 distinct documents. How deep it sits in those four has not been measured yet.

## Error analysis 2: right document, incomplete answer
- A "basic" question about a signal priority order counted as a retrieval hit.
- The generated answer was incomplete: it listed 3 of the 5 priority items and
  missed 2.
- Cause: the chunks containing the missing items ranked 7 to 17, but only the top
  6 chunks were given to the model.
- Implication: document-level hit rate overstates answer quality. This is one
  example, not yet confirmed across all questions.

## Experiments planned
Compare on the same 132 questions with an automatic grader:
1. Baseline: top 6 chunks
2. More chunks (k = 15)
3. Whole-document expansion around the best document
4. Evidence check for "not found" questions
5. Conflict check for conflicting-information questions

| Experiment | Answer correctness | Completeness | Not-found handled |
|---|---|---|---|
| Baseline (k = 6) | to be measured | to be measured | to be measured |