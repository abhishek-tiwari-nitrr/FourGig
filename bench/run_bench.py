"""How smart is the local model? Score it on the MMLU-Pro sample in Quick and Think-deeply mode.

Uses exactly the app's model, system prompt (from the Modelfile) and per-mode settings, so the
numbers describe what end users get. Each answer is saved as soon as it arrives, so an
interrupted run continues where it stopped.

Close the app first, then run:   python bench/run_bench.py            (both modes)
                                 python bench/run_bench.py quick      (one mode)
Results: bench/results/<mode>.jsonl and bench/results/summary.md
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server  # noqa: E402  (reuse the app's Ollama settings and helpers)

DATA = ROOT / "bench" / "data" / "mmlu_pro_sample.jsonl"
OUT = ROOT / "bench" / "results"
LETTERS = "ABCDEFGHIJ"
# Qwen's recommended instruction for multiple-choice questions (model card, "Best Practices").
INSTRUCTION = 'Please show your choice in the `answer` field with only the choice letter, e.g., "answer": "C".'
ANSWER_PATTERNS = [                                   # most specific first; the last match wins
    r'(?i:["\'*]*answer["\'*]*)\s*:\s*["\'*]*\(?([A-J])\)?',   # also `answer": "E"` and `**answer**: "F"`
    r'(?i:\banswer)\s*(?i:is|:)?\s*\**\s*\(?([A-J])\)?(?![A-Za-z])',
    r'\\boxed\{\s*\(?([A-J])\)?\s*\}',
]


def build_prompt(q: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(q["options"]))
    return f"{q['question']}\n\nOptions:\n{options}\n\n{INSTRUCTION}"


def extract_choice(text: str) -> str | None:
    for pattern in ANSWER_PATTERNS:
        hits = re.findall(pattern, text)
        if hits:
            return hits[-1].upper()
    m = re.fullmatch(r"\s*\(?([A-J])\)?[.)]?\s*", text)    # a bare "C" / "(C)" / "C."
    return m.group(1) if m else None


def ask(messages: list[dict], settings: dict) -> dict:
    """One chat turn exactly as the web page does it (same system prompt, settings and recovery)."""
    content, thinking, final = [], [], {}
    for line in server.chat_stream(messages, settings):
        chunk = json.loads(line)
        if chunk.get("error"):
            raise RuntimeError(chunk["error"])
        msg = chunk.get("message") or {}
        content.append(msg.get("content") or "")
        thinking.append(msg.get("thinking") or "")
        if chunk.get("done"):
            final = chunk
    return {**final, "content": "".join(content), "thinking": "".join(thinking)}


def rescore(r: dict) -> dict:
    """Score a saved answer with the current extractor (the first rows kept only the answer's tail)."""
    if r.get("answer") is not None:
        r["pred"] = extract_choice(r["answer"])
    elif r.get("pred") is None and r.get("answer_tail"):
        r["pred"] = extract_choice(r["answer_tail"])
    r["correct"] = r.get("pred") == r["gold"]
    return r


def run_mode(mode: str, questions: list[dict], tag: str = "") -> None:
    """Answer every question in `mode`; results go to <mode><tag>.jsonl (tag names another model)."""
    path = OUT / f"{mode}{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    base = server.MODES[mode]
    settings = {**base, "options": {**base["options"], "seed": 1234}}   # fixed seed: repeatable runs
    with path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if q["id"] in done:
                continue
            rec = {"id": q["id"], "category": q["category"], "gold": q["answer"], "pred": None}
            t0 = time.time()
            try:
                r = ask([{"role": "user", "content": build_prompt(q)}], settings)
                rec.update(pred=extract_choice(r["content"]), tokens=r.get("eval_count", 0),
                           tps=round(r.get("eval_count", 0) / max(r.get("eval_duration", 1) / 1e9, 1e-9), 1),
                           done_reason=r.get("done_reason"), recovered=r.get("recovered", False),
                           thinking_chars=len(r["thinking"]), answer=r["content"])
            except (OSError, ValueError, RuntimeError) as e:   # record it and keep going
                rec["error"] = str(e)
            rec["correct"] = rec["pred"] == q["answer"]
            rec["seconds"] = round(time.time() - t0, 1)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{mode} {i:>2}/{len(questions)}] {q['category']:<16} gold={q['answer']} "
                  f"pred={rec['pred']} {'OK ' if rec['correct'] else 'X  '} {rec['seconds']:>6}s "
                  f"{rec.get('tokens', 0):>5} tok", flush=True)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy of k out of n."""
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the questions where the two modes disagree."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summarize(modes: list[str]) -> str:
    runs = {}
    for mode in modes:
        path = OUT / f"{mode}.jsonl"
        if path.exists():
            runs[mode] = {r["id"]: rescore(r) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    lines = ["| Mode | Correct | Accuracy (95% CI) | Avg time / question | Avg tokens written "
             "| Answer recovered* | Errors / cut off |",
             "|---|---|---|---|---|---|---|"]
    for mode, rs in runs.items():
        n, k = len(rs), sum(r["correct"] for r in rs.values())
        lo, hi = wilson(k, n)
        avg_t = sum(r["seconds"] for r in rs.values()) / max(n, 1)
        avg_tok = sum(r.get("tokens", 0) for r in rs.values()) / max(n, 1)
        recovered = sum(1 for r in rs.values() if r.get("recovered"))
        bad = sum(1 for r in rs.values() if r.get("error") or r.get("done_reason") == "length")
        name = "Think deeply" if mode == "think" else "Quick"
        lines.append(f"| {name} | {k}/{n} | **{100 * k / n:.0f}%** ({100 * lo:.0f}-{100 * hi:.0f}%) | "
                     f"{avg_t:.0f} s | {avg_tok:.0f} | {recovered} | {bad} |")
    lines.append("| Random guessing | | 10% | | | | |")
    lines += ["", "*The model reasoned but forgot to write a visible answer; the app asked again with its notes."]
    if {"quick", "think"} <= runs.keys():
        common = runs["quick"].keys() & runs["think"].keys()
        b = sum(1 for i in common if runs["think"][i]["correct"] and not runs["quick"][i]["correct"])
        c = sum(1 for i in common if runs["quick"][i]["correct"] and not runs["think"][i]["correct"])
        lines += ["", f"On the same {len(common)} questions, Think deeply fixed {b} that Quick got wrong and "
                      f"broke {c} that Quick got right (exact McNemar test p = {mcnemar_p(b, c):.3f})."]
    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    modes = [m for m in sys.argv[1:] if m in server.MODES] or ["quick", "think"]
    questions = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    proc = server.start_ollama()
    try:
        server.ensure_model()
        for mode in modes:
            run_mode(mode, questions)
    finally:
        server.stop_ollama(proc)
    print("\n" + summarize(["quick", "think"]))


if __name__ == "__main__":
    main()
