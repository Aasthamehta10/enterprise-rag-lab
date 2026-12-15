from datasets import load_dataset
from collections import Counter

ds = load_dataset("onyx-dot-app/EnterpriseRAG-Bench", "questions")
questions = ds["test"]

slice_q = [q for q in questions if list(q["source_types"]) == ["confluence"]]

print("Confluence-only questions:", len(slice_q))
print(Counter(q["question_type"] for q in slice_q))

example = slice_q[0]
print("\n--- Example ---")
print("Type:", example["question_type"])
print("Question:", example["question"])
print("Gold answer:", example["gold_answer"])
print("Expected docs:", example["expected_doc_ids"])