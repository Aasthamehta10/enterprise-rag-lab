import json

import chromadb
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from src.chunking import chunk_text

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KEYWORDS = ["control plane", "oscillat", "capacity"]

questions = json.load(open("data/slice/questions.json", encoding="utf-8"))
q = next(x for x in questions if x["question_type"] == "basic")
doc_id = q["expected_doc_ids"][0]

# 1. Which chunks of the correct document contain the missing information?
docs = pq.read_table("data/slice/documents.parquet").to_pydict()
content = docs["content"][docs["doc_id"].index(doc_id)]
chunks = chunk_text(content)
print("Chunks in the correct document:", len(chunks))
for kw in KEYWORDS:
    where = [i for i, c in enumerate(chunks) if kw in c.lower()]
    print(f"Chunks containing '{kw}':", where)

# 2. Which chunks did search return, and at what rank?
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path="data/chroma").get_collection("enterprise_slice")
vec = model.encode(QUERY_PREFIX + q["question"], normalize_embeddings=True).tolist()
res = col.query(query_embeddings=[vec], n_results=100)

print("\nRanks of this document's chunks in the search results:")
for rank, m in enumerate(res["metadatas"][0], 1):
    if m["doc_id"] == doc_id:
        print(f"  rank {rank}: chunk {m['chunk_no']}")