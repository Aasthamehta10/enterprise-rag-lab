import pyarrow.parquet as pq
import statistics

t = pq.read_table("data/slice/documents.parquet").to_pydict()
lengths = [len(c) for c in t["content"]]

print("Documents:", len(lengths))
print("Shortest / median / longest (characters):",
      min(lengths), int(statistics.median(lengths)), max(lengths))
print("Over 10,000 characters:", sum(l > 10000 for l in lengths))

print("\nSample titles:")
for title in t["title"][:5]:
    print("-", title)

print("\nSample content (first 400 characters):")
print(t["content"][0][:400])