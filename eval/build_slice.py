import hashlib
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO = "onyx-dot-app/EnterpriseRAG-Bench"
KEEP_SOURCES = {"confluence", "google_drive"}
DISTRACTOR_RATE = 0.12  # share of other confluence/drive docs kept as distractors

# 1. Choose the questions for our slice
qs = load_dataset(REPO, "questions", split="test")
chosen = [
    q for q in qs
    if q["question_type"] == "info_not_found"
    or (q["source_types"] and set(q["source_types"]) <= KEEP_SOURCES)
]
gold_ids = {d for q in chosen for d in q["expected_doc_ids"]}
print(f"Questions in slice: {len(chosen)} | gold documents: {len(gold_ids)}")

# 2. Download the documents file (resumable)
path = hf_hub_download(REPO, "data/documents/test.parquet", repo_type="dataset")

# 3. Stream through it and keep gold docs + a fixed sample of distractors
def is_distractor(doc_id):
    bucket = int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 1000
    return bucket < DISTRACTOR_RATE * 1000

os.makedirs("data/slice", exist_ok=True)
pf = pq.ParquetFile(path)
writer = None
kept, found_gold = 0, set()

for batch in pf.iter_batches(batch_size=2000):
    t = pa.Table.from_batches([batch])
    ids = t.column("doc_id").to_pylist()
    srcs = t.column("source_type").to_pylist()
    mask = [
        (i in gold_ids) or (s in KEEP_SOURCES and is_distractor(i))
        for i, s in zip(ids, srcs)
    ]
    found_gold.update(i for i in ids if i in gold_ids)
    out = t.filter(pa.array(mask))
    if out.num_rows:
        if writer is None:
            writer = pq.ParquetWriter("data/slice/documents.parquet", out.schema)
        writer.write_table(out)
        kept += out.num_rows

if writer:
    writer.close()

with open("data/slice/questions.json", "w", encoding="utf-8") as f:
    json.dump([dict(q) for q in chosen], f, ensure_ascii=False, indent=2)

print(f"Documents kept: {kept}")
print(f"Gold documents found: {len(found_gold)} / {len(gold_ids)}")