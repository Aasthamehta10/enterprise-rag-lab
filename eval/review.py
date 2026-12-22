import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--verdict", default="incorrect")
parser.add_argument("--n", type=int, default=5)
args = parser.parse_args()

results = json.load(open(f"data/results/{args.name}.json", encoding="utf-8"))
questions = {q["question"]: q for q in json.load(open("data/slice/questions.json", encoding="utf-8"))}

shown = 0
for question, r in results.items():
    if r["verdict"] != args.verdict:
        continue
    print("=" * 80)
    print("TYPE:", r["type"], "| correct doc among sources:", r["doc_in_sources"])
    print("QUESTION:", question)
    print("\nGOLD:", questions[question]["gold_answer"])
    print("\nOURS:", r["answer"][:700])
    shown += 1
    if shown == args.n:
        break
    