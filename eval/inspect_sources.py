from datasets import load_dataset
from collections import Counter

ds = load_dataset("onyx-dot-app/EnterpriseRAG-Bench", "questions")
questions = ds["test"]

print("Source combinations across all questions:")
combos = Counter(tuple(sorted(q["source_types"])) for q in questions)
for combo, n in combos.most_common(15):
    print(n, combo)

for cat in ["info_not_found", "conflicting_info"]:
    print(f"\n--- {cat} ---")
    rows = [q for q in questions if q["question_type"] == cat]
    print(Counter(tuple(sorted(q["source_types"])) for q in rows))
    print("Example question:", rows[0]["question"])
    print("Expected docs:", rows[0]["expected_doc_ids"])