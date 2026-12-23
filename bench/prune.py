"""Training-free weight edit: remove the layer block the model needs least, and measure the effect.

Qwen3.5-4B has 32 layers built as 8 identical blocks of 4 (three Gated-DeltaNet layers + one full
attention layer; the GGUF stores this as full_attention_interval = 4). Deleting a whole block keeps
that pattern, so Ollama / llama.cpp still run the model. No retraining: kept weights are copied
byte-for-byte, only the layer numbering and the layer count change.

Close the app first, then:
  python bench/prune.py scan        # remove each block in turn; see how far answers drift
  python bench/prune.py build 2     # write runtime/prune/Qwen3.5-4B-Q4_K_M-lite.gguf without block 2
  python bench/prune.py compare     # original vs lite: size, GPU memory, speed, 28-question accuracy

Needs the `gguf` package:  python -m pip install --target tools/pylib --no-deps gguf
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "pylib"))
import server  # noqa: E402  (private Ollama helpers)
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

SRC = server.GGUF_FILE
WORK = server.RUNTIME_DIR / "prune"
LITE = WORK / "Qwen3.5-4B-Q4_K_M-lite.gguf"   # an experiment; the app never uses it
OUT = ROOT / "bench" / "results"
BLOCK = 4                                  # layers per block (qwen35.full_attention_interval)

# Fixed prompts with greedy decoding: the edited model's answers are compared with the original's.
PROBES = [
    "What is the capital of Australia?",
    "Explain photosynthesis in two sentences.",
    "What is 17 times 23? Show the steps.",
    "Write a Python function that reverses a string.",
    "Give three tips for a job interview.",
    "Translate 'Where is the train station?' into French.",
    "A shirt costs $40 after a 20% discount. What was the original price?",
    "Summarize the plot of Romeo and Juliet in one sentence.",
    "What causes the seasons on Earth?",
    "List the planets of the solar system in order.",
    "What is the difference between weather and climate?",
    "Write a haiku about the ocean.",
]
CHECKS = {2: "391", 6: "50", 0: "Canberra"}   # probe index -> text the answer must contain


def prune(src: Path, dst: Path, drop: set[int], note: str) -> None:
    """Copy the GGUF without the layers in `drop`, renumbering the rest."""
    r = GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    n_layers = r.fields[f"{arch}.block_count"].contents()
    keep = [i for i in range(n_layers) if i not in drop]
    new_index = {old: new for new, old in enumerate(keep)}
    w = GGUFWriter(dst, arch=arch, endianess=r.endianess)
    for name, field in r.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue                                     # GGUFWriter writes these itself
        vtype = field.types[0]
        value = field.contents()
        if name == f"{arch}.block_count":
            value = len(keep)
        elif name == "general.name":
            value = f"{value} lite ({len(keep)} of {n_layers} layers)"
        w.add_key_value(name, value, vtype, sub_type=field.types[-1] if vtype == GGUFValueType.ARRAY else None)
    w.add_key_value("general.description", note, GGUFValueType.STRING)
    tensors = []
    for t in r.tensors:
        name = t.name
        if name.startswith("blk."):
            layer = int(name.split(".")[1])
            if layer in drop:
                continue
            name = f"blk.{new_index[layer]}.{name.split('.', 2)[2]}"
        tensors.append(t)
        w.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in tensors:
        w.write_tensor_data(t.data)
    w.close()


def verify(src: Path, dst: Path, drop: set[int]) -> None:
    """Every kept tensor must be byte-identical (same type and shape) under its new layer number."""
    a, b = GGUFReader(src), GGUFReader(dst)
    keep = [i for i in range(len({t.name.split('.')[1] for t in a.tensors if t.name.startswith('blk.')}))
            if i not in drop]
    rename = {f"blk.{old}.": f"blk.{new}." for new, old in enumerate(keep)}
    out = {t.name: t for t in b.tensors}
    checked = 0
    for t in a.tensors:
        if t.name.startswith("blk.") and int(t.name.split(".")[1]) in drop:
            continue
        prefix = ".".join(t.name.split(".")[:2]) + "."
        new_name = rename[prefix] + t.name.split(".", 2)[2] if t.name.startswith("blk.") else t.name
        u = out.pop(new_name)
        assert u.tensor_type == t.tensor_type and list(u.shape) == list(t.shape), new_name
        assert (u.data == t.data).all(), f"bytes differ: {new_name}"
        checked += 1
    assert not out, f"unexpected extra tensors: {list(out)[:5]}"
    print(f"verified: {checked} tensors identical to the original; {len(drop)} layers removed")


def register(name: str, gguf: Path) -> None:
    """Add a GGUF to the private Ollama store, with the same recipe as the app (minus FROM)."""
    recipe = server.MODELFILE.read_text(encoding="utf-8").replace(f"FROM ./{SRC.name}", f"FROM {gguf}")
    mf = WORK / f"Modelfile.{name}"
    mf.write_text(recipe, encoding="utf-8")
    done = subprocess.run([server.find_ollama(), "create", name, "-f", str(mf)], capture_output=True, text=True,
                          env={**os.environ, "OLLAMA_HOST": server.OLLAMA_HOST})
    if done.returncode != 0:
        raise RuntimeError(f"ollama create {name} failed: {done.stderr[-400:]}")


def unregister(name: str) -> None:
    subprocess.run([server.find_ollama(), "rm", name], capture_output=True,
                   env={**os.environ, "OLLAMA_HOST": server.OLLAMA_HOST})


def answers(model: str) -> tuple[list[str], float]:
    """Greedy answers to the probe prompts, plus the average writing speed."""
    out, tps = [], []
    for p in PROBES:
        r = server.ollama_json("/api/chat", {
            "model": model, "stream": False, "think": False,
            "messages": [{"role": "user", "content": p}],
            "options": {"temperature": 0, "top_k": 1, "seed": 1, "num_predict": 64}}, timeout=600)
        out.append(r["message"]["content"])
        tps.append(r["eval_count"] / (r["eval_duration"] / 1e9))
    return out, sum(tps) / len(tps)


def drift(ref: list[str], new: list[str]) -> dict:
    """How far the answers stay the same as the original's (100% = identical start to finish)."""
    def shared(a: str, b: str) -> float:
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n / max(len(a), 1)
    return {"same_text_pct": round(100 * sum(map(shared, ref, new)) / len(ref)),
            "identical": sum(a == b for a, b in zip(ref, new)),
            "checks_passed": sum(want in new[i] for i, want in CHECKS.items())}


def save_answers(runs: dict[str, list[str]]) -> None:
    """Keep every full answer: JSON for scripts, Markdown for people."""
    (OUT / "prune_answers.json").write_text(
        json.dumps({"prompts": PROBES, "answers": runs}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Every answer from the layer scan", "",
             "Written by `bench/prune.py scan`: greedy decoding, thinking off, each answer stopped at 64 tokens.", ""]
    for i, prompt in enumerate(PROBES):
        lines += [f"## {i + 1}. {prompt}", ""]
        for removed, texts in runs.items():
            lines += [f"**Removed: {removed}**", "", "~~~~text", texts[i].strip("\n"), "~~~~", ""]
    (OUT / "prune_answers.md").write_text("\n".join(lines), encoding="utf-8")


def scan() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    proc = server.start_ollama()
    rows, runs = [], {}
    try:
        server.ensure_model()
        unregister("prune-smoke")                           # left over from a test run, if any
        ref, ref_tps = answers(server.MODEL_NAME)
        again, _ = answers(server.MODEL_NAME)               # control: the metric's noise floor
        runs["nothing (original)"] = ref
        rows.append({"removed": "nothing (original)", "tps": round(ref_tps, 1), **drift(ref, again)})
        print(json.dumps(rows[-1]), flush=True)
        n_blocks = SRC_LAYERS // BLOCK
        for b in range(n_blocks):
            layers = set(range(b * BLOCK, (b + 1) * BLOCK))
            tmp, name = WORK / f"drop-block-{b}.gguf", f"prune-test-{b}"
            t0 = time.time()
            prune(SRC, tmp, layers, note=f"Qwen3.5-4B Q4_K_M with layers {min(layers)}-{max(layers)} removed")
            try:
                register(name, tmp)
                new, tps = answers(name)
                label = f"block {b} (layers {min(layers)}-{max(layers)})"
                runs[label] = new
                rows.append({"removed": label, "tps": round(tps, 1), **drift(ref, new), "example": new[0][:70]})
            except (OSError, ValueError, RuntimeError, KeyError) as e:
                rows.append({"removed": f"block {b}", "error": str(e)[:200]})
            finally:
                unregister(name)                            # keep the store small
                tmp.unlink(missing_ok=True)
            print(json.dumps(rows[-1]) + f"  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        server.stop_ollama(proc)
    OUT.mkdir(parents=True, exist_ok=True)
    save_answers(runs)
    (OUT / "prune_scan.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["| Layers removed | Answers unchanged* | Identical answers (of 12) | Fact/math checks (of 3) | Writing speed |",
             "|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['removed']} | error: {r['error'][:60]} | | | |")
        else:
            lines.append(f"| {r['removed']} | {r['same_text_pct']}% | {r['identical']} | {r['checks_passed']} | "
                         f"{r['tps']} tok/s |")
    lines += ["", "*Average share of each answer that stays word-for-word the same as the original model's "
                  "(greedy decoding, 12 fixed prompts, first 64 tokens)."]
    (OUT / "prune_scan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def build(block: int) -> None:
    layers = set(range(block * BLOCK, (block + 1) * BLOCK))
    WORK.mkdir(parents=True, exist_ok=True)
    prune(SRC, LITE, layers, note=f"Qwen3.5-4B Q4_K_M with layers {min(layers)}-{max(layers)} removed "
                                  f"(training-free pruning; all other weights unchanged)")
    verify(SRC, LITE, layers)
    print(f"wrote {LITE.name}: {LITE.stat().st_size / 2**30:.2f} GiB (original {SRC.stat().st_size / 2**30:.2f} GiB)")


def speed(model: str) -> dict:
    """Same measurement as bench/tune.py: read a ~1,100-token prompt, write up to 256 tokens."""
    import tune
    r = server.ollama_json("/api/generate", {
        "model": model, "prompt": tune.PROMPT, "stream": False, "think": False,
        "options": {"num_predict": 256, "temperature": 0, "seed": 1}}, timeout=900)
    ps = [m for m in server.ollama_json("/api/ps")["models"] if m["name"].startswith(model + ":")][0]
    return {"gpu_gb": round(ps["size_vram"] / 1e9, 2), "gpu_pct": round(100 * ps["size_vram"] / ps["size"]),
            "prompt_tps": round(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9), 1),
            "gen_tps": round(r["eval_count"] / (r["eval_duration"] / 1e9), 1)}


def compare() -> None:
    """Original vs lite: file size, GPU memory, speed, and accuracy on the same 28 questions (Quick)."""
    import run_bench
    lite = "fourgig-lite"
    WORK.mkdir(parents=True, exist_ok=True)
    proc = server.start_ollama()
    try:
        server.ensure_model()
        register(lite, LITE)
        speeds = {name: speed(name) for name in (server.MODEL_NAME, lite)}
        questions = [json.loads(x) for x in run_bench.DATA.read_text(encoding="utf-8").splitlines() if x.strip()]
        original_name = server.MODEL_NAME
        server.MODEL_NAME = lite                          # chat_stream sends server.MODEL_NAME
        try:
            run_bench.run_mode("quick", questions, tag="-lite")
        finally:
            server.MODEL_NAME = original_name
    finally:
        server.stop_ollama(proc)

    def scored(path: Path) -> dict:                      # same scoring as run_bench.summarize
        return {r["id"]: run_bench.rescore(r)["correct"]
                for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    a, b = scored(OUT / "quick.jsonl"), scored(OUT / "quick-lite.jsonl")
    common = a.keys() & b.keys()
    gained = sum(1 for i in common if b[i] and not a[i])
    lost = sum(1 for i in common if a[i] and not b[i])
    so, sl = speeds[server.MODEL_NAME], speeds[lite]
    lines = [
        "| | Original (32 layers) | Lite (28 layers) | Change |", "|---|---|---|---|",
        f"| Model file | {SRC.stat().st_size / 2**30:.2f} GiB | {LITE.stat().st_size / 2**30:.2f} GiB | "
        f"{100 * (LITE.stat().st_size / SRC.stat().st_size - 1):+.0f}% |",
        f"| GPU memory (16K context) | {so['gpu_gb']} GB ({so['gpu_pct']}% on GPU) | {sl['gpu_gb']} GB "
        f"({sl['gpu_pct']}% on GPU) | {100 * (sl['gpu_gb'] / so['gpu_gb'] - 1):+.0f}% |",
        f"| Writing speed | {so['gen_tps']} tok/s | {sl['gen_tps']} tok/s | {100 * (sl['gen_tps'] / so['gen_tps'] - 1):+.0f}% |",
        f"| Prompt reading | {so['prompt_tps']} tok/s | {sl['prompt_tps']} tok/s | "
        f"{100 * (sl['prompt_tps'] / so['prompt_tps'] - 1):+.0f}% |",
        f"| MMLU-Pro sample, Quick mode | {sum(a[i] for i in common)}/{len(common)} | {sum(b[i] for i in common)}/{len(common)} "
        f"| {gained} gained, {lost} lost (McNemar p = {run_bench.mcnemar_p(gained, lost):.2f}) |"]
    (OUT / "prune_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


SRC_LAYERS = 32
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "bench"))
    if len(sys.argv) >= 2 and sys.argv[1] in ("scan", "compare"):
        if server.ollama_is_up():
            sys.exit("Close the app first (its Ollama is running on port 11435).")
        scan() if sys.argv[1] == "scan" else compare()
    elif len(sys.argv) == 3 and sys.argv[1] == "build":
        build(int(sys.argv[2]))
    else:
        sys.exit(__doc__)
