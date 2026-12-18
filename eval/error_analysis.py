import json

import chromadb
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

docs = pq.read_table("data/slice/documents.parquet", columns=["doc_id", "title"]).to_pydict()
titles = dict(zip(docs["doc_id"], docs["title"]))
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path="data/chroma").get_collection("enterprise_slice")
questions = json.load(open("data/slice/questions.json", encoding="utf-8"))

shown = 0
for q in questions:
    if q["question_type"] != "semantic":
        continue
    expected = set(q["expected_doc_ids"])
    vec = model.encode(QUERY_PREFIX + q["question"], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[vec], n_results=40)
    docs = []
    for m in res["metadatas"][0]:
        if m["doc_id"] not in docs:
            docs.append(m["doc_id"])
    if expected & set(docs[:5]):
        continue
    print("\nQUESTION:", q["question"])
    print("EXPECTED:", [titles[d] for d in expected])
    print("GOT TOP 3:", [titles[d] for d in docs[:3]])
    print("Rank of correct doc:", next((docs.index(d) + 1 for d in expected if d in docs), "not in top ~15"))
    shown += 1
    if shown == 6:
        break