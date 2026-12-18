import json
from collections import defaultdict

import chromadb
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path="data/chroma").get_collection("enterprise_slice")
questions = json.load(open("data/slice/questions.json", encoding="utf-8"))

stats = defaultdict(lambda: {"n": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "rec10": 0.0})

for q in questions:
    expected = set(q["expected_doc_ids"])
    if not expected:  # info_not_found questions have nothing to retrieve
        continue
    vec = model.encode(QUERY_PREFIX + q["question"], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=[vec], n_results=40)

    docs = []  # unique documents in rank order
    for m in res["metadatas"][0]:
        if m["doc_id"] not in docs:
            docs.append(m["doc_id"])

    s = stats[q["question_type"]]
    s["n"] += 1
    for k, hit, rec in [(5, "hit5", "rec5"), (10, "hit10", "rec10")]:
        found = expected & set(docs[:k])
        s[hit] += 1 if found else 0
        s[rec] += len(found) / len(expected)

print(f"{'category':28} {'n':>4} {'hit@5':>7} {'recall@5':>9} {'hit@10':>7} {'recall@10':>10}")
tot = {"n": 0, "hit5": 0, "hit10": 0, "rec5": 0.0, "rec10": 0.0}
for cat, s in sorted(stats.items()):
    print(f"{cat:28} {s['n']:>4} {s['hit5']/s['n']:>7.2f} {s['rec5']/s['n']:>9.2f} "
          f"{s['hit10']/s['n']:>7.2f} {s['rec10']/s['n']:>10.2f}")
    for k in tot:
        tot[k] += s[k]
print(f"{'ALL':28} {tot['n']:>4} {tot['hit5']/tot['n']:>7.2f} {tot['rec5']/tot['n']:>9.2f} "
      f"{tot['hit10']/tot['n']:>7.2f} {tot['rec10']/tot['n']:>10.2f}")