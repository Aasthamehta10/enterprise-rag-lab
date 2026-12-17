import json
import statistics
import pyarrow.parquet as pq


def chunk_text(text, size=1200, overlap=150):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


docs = pq.read_table("data/slice/documents.parquet").to_pydict()
questions = json.load(open("data/slice/questions.json", encoding="utf-8"))
gold_ids = {d for q in questions for d in q["expected_doc_ids"]}

all_chunks = []
for doc_id, title, content in zip(docs["doc_id"], docs["title"], docs["content"]):
    for i, piece in enumerate(chunk_text(content)):
        all_chunks.append({"doc_id": doc_id, "title": title, "chunk_no": i, "text": piece})

sizes = [len(c["text"]) for c in all_chunks]
print("Total chunks:", len(all_chunks))
print("Chunk size min / median / max:", min(sizes), int(statistics.median(sizes)), max(sizes))

tiny = [(i, t, len(c)) for i, t, c in zip(docs["doc_id"], docs["title"], docs["content"]) if len(c) < 100]
print("\nDocuments under 100 characters:", len(tiny))
print("Of those, gold documents:", sum(1 for i, _, _ in tiny if i in gold_ids))
for i, t, n in tiny[:5]:
    print("-", n, "chars |", t)