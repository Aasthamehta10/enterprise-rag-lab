from datasets import load_dataset
from collections import Counter

ds = load_dataset("onyx-dot-app/EnterpriseRAG-Bench", "questions")
questions = ds["test"]

print("Total questions:", len(questions))
print(Counter(questions["question_type"]))