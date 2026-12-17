import chromadb
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

from src.chunking import chunk_text

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH = 128

docs = pq.read_table("data/slice/documents.parquet").to_pydict()

ids, texts, metas = [], [], []
for doc_id, title, content in zip(docs["doc_id"], docs["title"], docs["content"]):
    if len(content) < 100:  # drop junk documents
        continue
    for i, piece in enumerate(chunk_text(content)):
        ids.append(f"{doc_id}:{i}")
        texts.append(f"{title}\n{piece}")  # title helps retrieval
        metas.append({"doc_id": doc_id, "title": title, "chunk_no": i})

print("Chunks to embed:", len(texts))

model = SentenceTransformer(MODEL_NAME)
client = chromadb.PersistentClient(path="data/chroma")
col = client.get_or_create_collection("enterprise_slice", metadata={"hnsw:space": "cosine"})

done = col.count()
print("Already stored:", done)

for start in range(done, len(texts), BATCH):
    end = start + BATCH
    vecs = model.encode(texts[start:end], normalize_embeddings=True).tolist()
    col.add(ids=ids[start:end], documents=texts[start:end],
            embeddings=vecs, metadatas=metas[start:end])
    if (start // BATCH) % 20 == 0:
        print(f"{min(end, len(texts))} / {len(texts)}")

print("Done. Stored chunks:", col.count())