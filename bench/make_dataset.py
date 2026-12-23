"""Build the fixed benchmark sample once: 2 random MMLU-Pro questions from each of its 14 subjects.

MMLU-Pro (TIGER-Lab, MIT license) has 12,000 hard multiple-choice questions with 10 options each,
so random guessing scores about 10%. The sample is saved to bench/data/mmlu_pro_sample.jsonl and
committed, so every run (and anyone cloning the repo) uses exactly the same questions.

Standard library only: rows are fetched from the Hugging Face dataset viewer API.
Run once:   python bench/make_dataset.py
"""
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data" / "mmlu_pro_sample.jsonl"
API = "https://datasets-server.huggingface.co/filter"
SUBJECTS = ["biology", "business", "chemistry", "computer science", "economics", "engineering", "health",
            "history", "law", "math", "other", "philosophy", "physics", "psychology"]
PER_SUBJECT, SEED = 2, 42


def fetch(subject: str, offset: int) -> dict:
    query = urllib.parse.urlencode({"dataset": "TIGER-Lab/MMLU-Pro", "config": "default", "split": "test",
                                    "where": f"\"category\"='{subject}'", "offset": offset, "length": 1})
    with urllib.request.urlopen(f"{API}?{query}", timeout=60) as r:
        return json.load(r)


rng = random.Random(SEED)
rows = []
for subject in SUBJECTS:
    total = fetch(subject, 0)["num_rows_total"]
    for offset in sorted(rng.sample(range(total), PER_SUBJECT)):
        row = fetch(subject, offset)["rows"][0]["row"]
        options = [str(o) for o in row["options"]]
        assert row["answer"] in "ABCDEFGHIJ"[: len(options)], row["question_id"]
        rows.append({"id": int(row["question_id"]), "category": subject, "question": row["question"],
                     "options": options, "answer": row["answer"]})
    print(f"{subject:<17} {total:>5} questions -> sampled {PER_SUBJECT}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} questions to {OUT}")
