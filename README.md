# FourGig

A private AI chat that runs **entirely on a 2019 laptop with a 4 GB graphics card**.
No cloud, no account, and no internet needed once it's set up.

![The chat page answering a tricky discount question in Think deeply mode](docs/screenshot-light.jpg)

| | |
|---|---|
| **Model** | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) by the Qwen team: the official release with **no extra fine-tuning**, as a 4-bit GGUF (Q4_K_M, quantized by [Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)) |
| **Runs on** | HP Pavilion Gaming 15 · NVIDIA GTX 1050 (4 GB) · Intel i5-9300H · 16 GB RAM · Windows 11 |
| **Speed** | about 18 tokens/s (roughly 13 words per second), with the whole model on the GPU |
| **Privacy** | everything stays on this computer; the page and the model only listen on `127.0.0.1` |

## The experiments

| Question | Answer | Details |
|---|---|---|
| Can the whole model fit on a 4 GB card? | Yes, after tuning: from 60% to 100% on the GPU, and from 12.4 to 18.0 tokens/s | [Tuning](#how-it-was-tuned-for-a-4-gb-gpu) |
| How smart is it? | 12 of 28 hard questions right in Quick mode, 8 of 10 in Think deeply mode | [Benchmark](#how-smart-is-it-measured-not-guessed) |
| Can you cut layers out without retraining? | Yes, but not for free: 10% smaller, 11% faster, and a third of the correct answers lost | [Full report](docs/layer-ablation.md) |

The scripts are in `bench/`, and every result, including each answer the models gave, is in `bench/results/`.

## What you get

- **A clean chat page** with answers that stream in as they're written: headings, lists, tables, and code blocks with copy buttons, in light or dark mode, on desktop or phone-size screens.
- **⚡ Quick** mode for everyday questions and **🧠 Think deeply** mode for math, logic and tricky questions. You can open the model's reasoning to watch it think.
- **A Stop button, New chat, and chats remembered in the browser.** You get friendly messages instead of errors, and a "Try again" button.
- **Everything stays in this folder.** The app starts its own private Ollama (port 11435, model store in `runtime/`), so your normal Ollama setup and models are never touched. Closing the app frees all GPU memory.

## Quick start (Windows)

1. Install [Ollama](https://ollama.com/download) (version 0.30 or newer, needed for Qwen3.5) and [Python 3](https://www.python.org/downloads/). Nothing else is needed: the app uses only Python's standard library.
2. Get the code, then put the model (2.7 GB) in its `models` folder:
   ```powershell
   git clone https://github.com/abhishek-tiwari-nitrr/FourGig.git
   cd FourGig
   curl.exe -L -o models\Qwen3.5-4B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
   ```
3. Double-click **`start.bat`**. On the first start, the app adds the model to its private Ollama store, which takes about a minute. Then your browser opens **http://127.0.0.1:8765**.

Keep the black window open while you chat. Close it to stop everything.

## How smart is it? (measured, not guessed)

The test uses 28 hard multiple-choice questions from [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro),
2 from each of its 14 subjects, with 10 options each, so guessing scores about 10%.
The model is run exactly as the app runs it (same prompt and settings), with `python bench\run_bench.py`.

| Mode | Correct | Accuracy | Time per question |
|---|---|---|---|
| ⚡ Quick | 12 / 28 | **43%** | 21 s |
| 🧠 Think deeply | 8 / 10* | **80%** | 3.4 min |
| Random guessing | | 10% | |

*The Think deeply run was stopped after 10 of the 28 questions. Each one takes about 3.4 minutes,
because the model writes about 3,300 tokens of reasoning. On those same 10 questions Quick got 5 right,
so thinking fixed 3 answers and broke none. Ten questions is too few to call the difference proven
(the sign test gives p = 0.25). To finish the remaining 18, which takes about an hour, run
`python bench\run_bench.py think`; it resumes where it stopped.

For reference, Qwen reports 79.1% on all of MMLU-Pro with thinking, using the full-precision model.
The 80% here is consistent with that, but it comes from a small sample.

**What it's good at:** explaining things simply, writing and polishing emails or messages, summaries,
brainstorming, everyday questions, short code, and step-by-step math (use Think deeply).

**Where it's weaker:** rare facts and anything recent (it has no internet, and small models can
confidently make things up), long or complex programming projects, and very long documents.
Its context is 16K tokens, about 12,000 words for the whole conversation. Think deeply mode
takes about a minute for an everyday question on this GPU, and 3 to 4 minutes for hard ones like those above.

## How it was tuned for a 4 GB GPU

Measured with `bench/tune.py` on the GTX 1050. Each row starts a fresh Ollama and loads the model from scratch.

| Setting | Context | On GPU | Read prompt | Write answer | Cold load |
|---|---|---|---|---|---|
| Plain Ollama defaults | 16K | 60% (2.44 of 4.05 GB) | 254.8 tok/s | **12.4 tok/s** | 41.2 s |
| + flash attention + 8-bit KV cache | 16K | 63% (2.41 of 3.84 GB) | 248.9 tok/s | **12.7 tok/s** | 43.1 s |
| + 256 MB safety margin (instead of 1 GB) | 16K | 100% (3.22 of 3.22 GB) | 290.5 tok/s | **18.0 tok/s** | 30.6 s |
| same, 8K context | 8K | 100% (3.03 of 3.03 GB) | 291.4 tok/s | **17.8 tok/s** | 33.6 s |
| same, 32K context | 32K | 76% (3.22 of 4.24 GB) | 270.8 tok/s | **14.6 tok/s** | 35.8 s |

What made the difference, in order of impact:

1. **Picking the right model.** Qwen3.5-4B scores far above other models that fit in 4 GB.
   On its model card it gets 79.1 on MMLU-Pro and 76.2 on GPQA Diamond, against 69.4 and 58.6
   for Gemma 4 E4B, the next-best candidate, which is also too big for this GPU.
2. **4-bit weights (Q4_K_M).** These shrink the model from 8.4 GB to 2.7 GB. Unsloth used an
   importance matrix to choose which weights keep more precision, so the quality loss is small.
   That loss was not measured here: the model card's scores are for the full 16-bit model.
3. **A 256 MB instead of 1 GB VRAM safety margin.** Ollama's engine (llama.cpp) keeps 1 GB of
   VRAM free by default. On a 4 GB card that pushed 11 of 33 layers onto the much slower CPU.
   With `LLAMA_ARG_FIT_TARGET=256` the whole model fits on the GPU, giving
   **+42% writing speed, +17% prompt speed and a 29% faster load**.
4. **Flash attention + 8-bit KV cache.** The KV cache is the model's memory of the
   conversation; storing it in 8 bits halves its size. That makes room for a 16K context
   while staying 100% on the GPU. Only 8 of the model's 32 layers use classic attention,
   so this memory is small anyway.
5. **16K context.** It's as fast as 8K. 32K no longer fits and drops to 14.6 tok/s.
6. **Qwen's recommended sampling for each mode**, plus a short system prompt asking for
   friendly, plain-language, well-formatted answers with plain-text math instead of LaTeX.
7. **A safety net for Think deeply.** Now and then the model writes its whole answer inside its
   reasoning and forgets to show it. When that happens, the app automatically asks again with
   the model's own notes, so you always get an answer.
8. **A cap on RAM use.** By default llama.cpp keeps every past prompt's state in RAM, up to 8 GB.
   In a long session it reached 5.8 GB, and the app used about 10 GB of this 16 GB laptop.
   Two changes fix that: the prompt cache is off (`LLAMA_ARG_CACHE_RAM=0`), and saved model
   states are capped at 4 per chat (`LLAMA_ARG_CTX_CHECKPOINTS=4`). The model server now stays at
   about 1 GB of RAM no matter how long you chat. The current conversation is still cached on the GPU.

Reproduce everything with the app closed:

```powershell
python bench\tune.py          # speed and GPU memory for each setting  -> bench\results\tune.md
python bench\run_bench.py     # accuracy, Quick vs Think deeply         -> bench\results\summary.md
```

## Experiment: removing layers without retraining

Can you make the model smaller and faster by simply taking some of its layers out? Qwen3.5-4B is built
from 8 identical blocks of 4 layers. `bench/prune.py` removes one block at a time, copies all the other
weights byte for byte, and asks each edited model the same 12 questions. Three of them have an answer
that can be checked: Australia's capital, 17 × 23, and the price of a shirt before a discount.

| Layers removed | Checks passed (of 3) | What happened | Writing speed |
|---|---|---|---|
| none (original) | 3 | for comparison | 18.8 tok/s |
| 0-3 | 0 | nothing but noise: "35e n2m .m1the9254q…" | 21.0 tok/s |
| 4-7 | 3 | facts mostly hold, but Romeo and Juliet choose to live | 20.8 tok/s |
| **8-11** | **3** | **the best of the eight: short and mostly correct** | **21.3 tok/s** |
| 12-15 | 2 | takes 20% of the sale price, not of the original | 20.9 tok/s |
| 16-19 | 2 | 17 × 23 = 105 | 20.8 tok/s |
| 20-23 | 1 | 17 × 23 = 248, and four of the eight planets are missing | 20.8 tok/s |
| 24-27 | 1 | 17 × 23 = 416, and there are "seven planets", starting with Jupiter | 20.8 tok/s |
| 28-31 | 1 | mixes Chinese into its English and gets stuck repeating words | 20.9 tok/s |

The first block turned out to be essential, and layers 4 to 11 the easiest to lose. So layers 8 to 11
were removed to make a smaller model, which was then compared with the full one:

| | Full model (32 layers) | Without layers 8-11 | Change |
|---|---|---|---|
| Model file | 2.55 GiB | 2.30 GiB | **−10%** |
| GPU memory (16K context) | 3.22 GB | 2.90 GB | **−10%** |
| Writing speed | 18.0 tok/s | 20.0 tok/s | **+11%** |
| Prompt reading | 289 tok/s | 332 tok/s | **+15%** |
| 28-question test (Quick mode) | 12/28 (43%) | 8/28 (29%) | **9 answers lost, 5 gained** |

**Result:** the smaller model is faster but clearly less useful, so **the app keeps the full model**.
Twenty-eight questions are too few to prove the drop (p = 0.42), but nothing here suggests the
trade is worth it without some retraining afterwards.

The [full report](docs/layer-ablation.md) covers the method, the limits and how to run it again.
[Every answer from every edited model](bench/results/prune_answers.md) is there to read, too.

## Project layout

```text
start.bat          double-click launcher
server.py          web server + private Ollama manager (Python standard library only)
web/               the chat page: index.html, style.css, app.js (+ marked and DOMPurify in vendor/)
models/            the GGUF weights (not in git), Modelfile, download and usage notes, Apache-2.0 license
bench/             tune.py (speed/VRAM), run_bench.py (accuracy), prune.py (layer removal),
                   make_dataset.py, data/, results/
docs/              the layer-removal report and screenshots
runtime/           private Ollama store and logs (created on first run, not in git)
tools/             the gguf Python package used by bench/prune.py (installed locally, not in git)
```

## Customize

- **Name and look:** set `APP_NAME` and `MODEL_LABEL` at the top of `server.py`; the colors are CSS variables at the top of `web/style.css`.
- **Personality / answer style:** edit the `SYSTEM` text in `models/Modelfile`. The page reads it on every message, so changes apply right away.
- **Model settings** (`PARAMETER` lines): after editing them, delete the `runtime` folder so the app re-registers the model on its next start.

## Troubleshooting

- **The first start takes a few minutes.** On older GPUs the NVIDIA driver compiles Ollama's GPU code once and caches it, and Windows reads the 2.7 GB model from disk. Later starts are much faster.
- **The status says "xx% on GPU" instead of "fully on GPU".** Another program is using GPU memory (a game, a video editor, a browser using the GPU). Close it and restart the app.
- **"Port 8765 is busy".** The app is already running. Open http://127.0.0.1:8765.
- **The answer stops early with "cut off at the length limit".** Quick answers are capped at 2,048 tokens and Think deeply at 8,192. Ask for a shorter answer or split the question.

## Credits and licenses

- **Model:** [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) © Qwen team, Alibaba Cloud, Apache-2.0 (`models/LICENSE`). GGUF quantization by [Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF). The app uses the weights unchanged; they aren't part of this repository.
- **Runtime:** [Ollama](https://ollama.com) (MIT), which uses [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- **Page libraries:** [marked](https://github.com/markedjs/marked) (MIT) and [DOMPurify](https://github.com/cure53/DOMPurify) (Apache-2.0 or MPL-2.0); their licenses are in `web/vendor/`.
- **Benchmark questions:** [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) by TIGER-Lab (MIT): 28 questions, 2 from each of its 14 subjects.
- **This project's code:** MIT (`LICENSE`).
