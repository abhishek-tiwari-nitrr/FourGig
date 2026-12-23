"""Find the settings that keep the whole model on a small (4 GB) GPU, and how fast it runs.

For each setting it starts a fresh private Ollama, loads the model and measures:
  * how much of the model sits on the GPU (the rest runs on the much slower CPU)
  * prompt-reading speed and answer-writing speed, in tokens per second
  * cold load time

Close the app first, then run:   python bench/tune.py
Results: bench/results/tune.md and tune.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server  # noqa: E402  (reuse the app's Ollama settings and helpers)

OUT = ROOT / "bench" / "results"

# (label, extra environment for Ollama, request options)
DEFAULT_MARGIN = {"LLAMA_ARG_FIT_TARGET": "1024"}   # llama.cpp's default safety margin (MB)
CONFIGS = [
    ("Plain Ollama defaults", {**DEFAULT_MARGIN, "OLLAMA_FLASH_ATTENTION": "", "OLLAMA_KV_CACHE_TYPE": ""},
     {"num_ctx": 16384}),
    ("+ flash attention + 8-bit KV cache", DEFAULT_MARGIN, {"num_ctx": 16384}),
    ("+ 256 MB safety margin (instead of 1 GB)", {"LLAMA_ARG_FIT_TARGET": "256"}, {"num_ctx": 16384}),
    ("same, 8K context", {"LLAMA_ARG_FIT_TARGET": "256"}, {"num_ctx": 8192}),
    ("same, 32K context", {"LLAMA_ARG_FIT_TARGET": "256"}, {"num_ctx": 32768}),
]

PASSAGE = ("Photosynthesis is the process plants, algae and some bacteria use to turn light energy into "
           "chemical energy. Inside chloroplasts, chlorophyll absorbs mostly blue and red light. Water is "
           "split, releasing oxygen, and the energy is stored in ATP and NADPH. In the Calvin cycle these "
           "molecules power the fixing of carbon dioxide into sugars that the plant uses to grow. ")
PROMPT = PASSAGE * 12 + "\nIn three sentences, explain what the passage says to a 12-year-old."


def measure(label: str, env: dict, options: dict) -> dict:
    print(f"\n=== {label} | ctx {options['num_ctx']} ===", flush=True)
    t0 = time.time()
    proc = server.start_ollama(env)
    try:
        started = time.time() - t0
        server.ensure_model()
        t1 = time.time()
        r = server.ollama_json("/api/generate", {
            "model": server.MODEL_NAME, "prompt": PROMPT, "stream": False, "think": False,
            "options": {**options, "num_predict": 256, "temperature": 0, "seed": 1},
        }, timeout=900)
        first_call = time.time() - t1
        ps = [m for m in server.ollama_json("/api/ps")["models"] if m["name"].startswith(server.MODEL_NAME)][0]
        row = {
            "label": label, "num_ctx": options["num_ctx"], "env": env,
            "gpu_percent": round(100 * ps["size_vram"] / ps["size"]),
            "total_gb": round(ps["size"] / 1e9, 2), "vram_gb": round(ps["size_vram"] / 1e9, 2),
            "prompt_tokens": r["prompt_eval_count"],
            "prompt_tps": round(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9), 1),
            "gen_tokens": r["eval_count"],
            "gen_tps": round(r["eval_count"] / (r["eval_duration"] / 1e9), 1),
            "load_s": round(r["load_duration"] / 1e9, 1),
            "server_start_s": round(started, 1), "first_answer_s": round(first_call, 1),
        }
    except (OSError, ValueError, KeyError, IndexError) as e:
        row = {"label": label, "num_ctx": options["num_ctx"], "env": env, "error": str(e)}
    finally:
        server.stop_ollama(proc)
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    if server.ollama_is_up():
        sys.exit("The app's Ollama is already running on port 11435. Close the app first.")
    rows = [measure(*c) for c in CONFIGS]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tune.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["| Setting | Context | On GPU | Read prompt | Write answer | Cold load |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['label']} | {r['num_ctx'] // 1024}K | error: {r['error']} | | | |")
        else:
            lines.append(f"| {r['label']} | {r['num_ctx'] // 1024}K | {r['gpu_percent']}% "
                         f"({r['vram_gb']} of {r['total_gb']} GB) | {r['prompt_tps']} tok/s | "
                         f"**{r['gen_tps']} tok/s** | {r['load_s']} s |")
    (OUT / "tune.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
