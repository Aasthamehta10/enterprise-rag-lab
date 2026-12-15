import pyarrow.parquet as pq
from collections import Counter
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
path = "datasets/onyx-dot-app/EnterpriseRAG-Bench/data/documents/test.parquet"

with fs.open(path, "rb") as f:
    pf = pq.ParquetFile(f)
    print("Rows:", pf.metadata.num_rows)
    print("Row groups:", pf.metadata.num_row_groups)
    print("Rows in first group:", pf.metadata.row_group(0).num_rows)
    print(pf.schema_arrow)

    # read only the small source_type column from the first chunk
    t = pf.read_row_group(0, columns=["source_type"])
    print(Counter(t.column("source_type").to_pylist()))