import argparse
import json
import os
import time
from collections import defaultdict

from groq import RateLimitError

from src.rag import MODEL, _llm, answer

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="label for this experiment, e.g. baseline_k6")
parser.add_argument("--k", type=int, default=6, help="number of chunks given to the model")
parser.add_argument("--limit", type=int, default=None, help="only run the first N questions (for testing)")
args = parser.parse_args()

os.makedirs("data/results", exist_ok=True)
out_path = f"data/results/{args.name}.json"
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

questions = json.load(open("data/slice/questions.json", encoding="utf-8"))
if args.limit:
    questions = questions[: args.limit]


def call_with_retry(fn):
    for attempt in range(1, 6):
        try:
            return fn()
        except RateLimitError:
            wait = 20 * attempt
            print(f"  rate limited, waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Too many rate-limit errors, try again later")


def judge(question, gold, ours):
    prompt = (
        "You are grading an answer against a reference answer.\n\n"
        f"Question: {question}\n\nReference answer: {gold}\n\nAnswer to grade: {ours}\n\n"
        "Reply with exactly one word:\n"
        "CORRECT if the answer contains all the key facts of the reference answer,\n"
        "PARTIAL if it has some key facts but misses or changes others,\n"
        "INCORRECT if it is wrong, off-topic, or says the information is not available."
    )
    resp = call_with_retry(lambda: _llm.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0))
    text = resp.choices[0].message.content.upper()
    if "INCORRECT" in text:
        return "incorrect"
    if "PARTIAL" in text:
        return "partial"
    if "CORRECT" in text:
        return "correct"
    return "unparsed"


for i, q in enumerate(questions, 1):
    key = q["question"]
    if key in results:
        continue
    res = call_with_retry(lambda: answer(key, k=args.k))
    ours = res["answer"]
    expected = set(q["expected_doc_ids"])
    source_ids = {s["doc_id"] for s in res["sources"]}

    if q["question_type"] == "info_not_found":
        verdict = "correct" if "NOT FOUND" in ours.upper() else "incorrect"
    else:
        verdict = judge(key, q["gold_answer"], ours)

    results[key] = {
        "type": q["question_type"],
        "verdict": verdict,
        "doc_in_sources": bool(expected & source_ids) if expected else None,
        "answer": ours,
    }
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{i}/{len(questions)} [{q['question_type']}] {verdict}")
    time.sleep(2)

# Summary by category
by_cat = defaultdict(lambda: defaultdict(int))
for r in results.values():
    c = by_cat[r["type"]]
    c["n"] += 1
    c[r["verdict"]] += 1
    if r["doc_in_sources"]:
        c["doc_hit"] += 1

print(f"\nExperiment: {args.name} (k={args.k})")
print(f"{'category':28} {'n':>4} {'correct':>8} {'partial':>8} {'incorrect':>10} {'doc_in_src':>11}")
tot = defaultdict(int)
for cat, c in sorted(by_cat.items()):
    print(f"{cat:28} {c['n']:>4} {c['correct']/c['n']:>8.2f} {c['partial']/c['n']:>8.2f} "
          f"{c['incorrect']/c['n']:>10.2f} {c['doc_hit']/c['n']:>11.2f}")
    for k in ("n", "correct", "partial", "incorrect", "doc_hit"):
        tot[k] += c[k]
print(f"{'ALL':28} {tot['n']:>4} {tot['correct']/tot['n']:>8.2f} {tot['partial']/tot['n']:>8.2f} "
      f"{tot['incorrect']/tot['n']:>10.2f} {tot['doc_hit']/tot['n']:>11.2f}")