# Enterprise RAG Lab: Specification

**Status:** Draft v1 | **Author:** <your name> | **Date:** 15 Dec 2026

## 1. Purpose
Build and evaluate a retrieval-augmented generation (RAG) pipeline for
company-internal knowledge, using the EnterpriseRAG-Bench dataset. The project
measures a baseline system, finds where it fails, and improves it, with
before/after numbers.

## 2. Problem statement
Company knowledge is spread across wikis, shared drives, tickets, and chats,
and it contains outdated and contradictory versions. A plain RAG system
retrieves confidently but can (a) answer questions the documents don't
cover, (b) silently pick one side of a contradiction, and (c) miss
information that is spread across several documents.

## 3. Users
**Primary persona:** a customer-success or platform engineer at a mid-size
company who needs reliable answers from internal runbooks and documents, and
needs to know when the answer is missing or disputed.

## 4. Scope (v1)
- **Sources:** Confluence and Google Drive documents only
- **Questions:** Confluence-only, Google Drive-only, and Confluence+Drive
  questions, plus all 20 info-not-found questions (about 130 in total, TBC)
- **Corpus:** the gold documents for those questions plus a fixed random
  sample of other Confluence/Drive documents as distractors (about 3,500 to
  4,500 documents, TBC)

## 5. Goals and acceptance criteria

**G1: Cited answers.**
As a user, I get an answer with references to the source documents.
- Every answer lists the document IDs and titles it used
- Cited documents come from the retrieved set, not invented

**G2: "Not found" handling.**
As a user, when the documents don't contain the answer, the system says so
instead of guessing.
- On the 20 info-not-found questions, the system's "not found" rate is
  measured and reported before and after improvement

**G3: Conflict awareness.**
As a user, when documents disagree, I'm told about the disagreement and which
documents are involved.
- On the conflicting-info questions in the slice, the system's answers are
  reviewed manually and reported as case studies (the sample is small, so no
  percentage claims)

**G4: Measured quality.**
As the developer, I can run one command that scores the system on the slice.
- Report: answer correctness, answer completeness, document recall, and
  number of irrelevant documents retrieved
- Report results by question category, for the baseline and for each
  improvement

## 6. Non-goals
- Slack, Gmail, Jira, GitHub, HubSpot, Linear, and Fireflies data
- The full 500k-document corpus
- A polished user interface (a simple CLI or notebook is enough)
- Leaderboard submission or claims of leaderboard-comparable scores, because
  we evaluate on a subset
- Fine-tuning models

## 7. Data
- Source: EnterpriseRAG-Bench (MIT license), fictional company "Redwood
  Inference"
- Questions include a gold answer, answer facts, and the expected document IDs
- Local files (not committed to git): `data/slice/documents.parquet`,
  `data/slice/questions.json`, built by `eval/build_slice.py`

## 8. Planned architecture
1. **Ingest:** load the slice documents
2. **Chunk:** split documents, keeping the document ID and title with each chunk
3. **Embed and store:** embeddings into a vector store (Chroma or similar)
4. **Retrieve:** top-k chunks for a question
5. **Generate:** LLM answer with citations
6. **Improve (LangGraph):** an evidence-check step (G2) and a conflict-check
   step (G3)
7. **Evaluate:** score answers against gold answers and expected documents

Technology choices and reasons go in `docs/decisions.md`.

## 9. Evaluation plan
- **Baseline:** steps 1 to 5, scored on the full slice
- **Improved:** steps 1 to 6, scored on the same slice
- **Judging:** a language model compares each answer to the gold answer and
  answer facts; a sample of judgments is checked by hand to confirm the
  judge is reasonable
- **Comparison:** one results table, baseline vs improved, per category

## 10. Risks and open questions
| Risk | Plan |
|---|---|
| Small number of conflicting-info questions | Present as case studies, not statistics |
| Embedding thousands of documents is slow on a laptop CPU | Fixed-size distractor sample; cache embeddings |
| LLM judge may be inconsistent | Hand-check a sample of judgments |
| API rate limits or cost | Use a free-tier model; cache responses |
| Distractor sampling makes retrieval easier than the real corpus | State this clearly in the README |

## 11. Milestones
- **Day 1:** repo, data exploration, this spec
- **Day 2:** slice built and inspected, architecture and decision notes
- **Day 3:** baseline pipeline and scores
- **Day 4:** improvements and re-scoring
- **Day 5:** results table, README, retrospective