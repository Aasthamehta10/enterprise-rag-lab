import json

from src.rag import answer

questions = json.load(open("data/slice/questions.json", encoding="utf-8"))
q = next(x for x in questions if x["question_type"] == "basic")

result = answer(q["question"], k=15)
print("QUESTION:", q["question"])
print("\nGOLD ANSWER:", q["gold_answer"])
print("\nOUR ANSWER:", result["answer"])
print("\nSOURCES USED:")
for i, s in enumerate(result["sources"], 1):
    print(f"[{i}] {s['title']}  ({s['doc_id']})")
print("\nCORRECT DOC IDS:", q["expected_doc_ids"])