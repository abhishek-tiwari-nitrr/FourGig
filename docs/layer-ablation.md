# Removing layers from Qwen3.5-4B, without retraining

**Question.** Which layers can the model do without, and is a smaller model worth it on a 4 GB graphics card?

**Answer.** Not without retraining. Taking out layers 8 to 11 makes the model 10% smaller and 11% faster, but it drops from 12 to 8 correct answers out of 28. FourGig ships the full model.

## Method

- **Model.** Qwen3.5-4B as a 4-bit GGUF (Q4_K_M). Its 32 layers are 8 identical blocks of 4: three Gated DeltaNet layers (linear attention), then one full-attention layer.
- **The edit.** One whole block is removed at a time, so that pattern stays intact and the file still runs in Ollama. The other layers are renumbered and copied byte for byte. `prune.py build` compares every kept tensor with the original.
- **The test.** Each edited model answers the same 12 prompts with thinking off and greedy decoding (always the most likely token), and stops after 64 tokens.
- **The scores.** Three checks for facts and arithmetic: Australia's capital must include "Canberra", 17 × 23 must give "391", and a shirt that costs $40 after a 20% discount must come out at "50". A second score is how much of each answer stays identical to the original model's, counted from its first character.
- **Control.** The original model ran twice and gave the same 12 answers both times, so every difference below comes from the edit.
- **Hardware.** GTX 1050 (4 GB), Intel i5-9300H, 16 GB RAM, Windows 11.

The whole scan was run twice, a week apart. All nine rows got the same scores both times.

## One block at a time

| Layers removed | Checks passed (of 3) | Text unchanged | Writing speed |
|---|---|---|---|
| none | 3 | 100% | 18.8 tok/s |
| 0-3 (block 0) | 0 | 0% | 21.0 tok/s |
| 4-7 (block 1) | 3 | 2% | 20.8 tok/s |
| **8-11 (block 2)** | **3** | **4%** | **21.3 tok/s** |
| 12-15 (block 3) | 2 | 4% | 20.9 tok/s |
| 16-19 (block 4) | 2 | 2% | 20.8 tok/s |
| 20-23 (block 5) | 1 | 1% | 20.8 tok/s |
| 24-27 (block 6) | 1 | 4% | 20.8 tok/s |
| 28-31 (block 7) | 1 | 1% | 20.9 tok/s |

The damage shows best in the answers. This is what each model said to "List the planets of the solar system in order":

| Layers removed | Answer |
|---|---|
| none | All eight, in order. |
| 0-3 | `35213m32435355555555…` and so on. Every answer is noise. |
| 4-7 | All eight, with Neptune before Uranus. Then it adds Pluto and Haumea. |
| 8-11 | In order as far as Saturn, where the 64-token limit cut it off. |
| 12-15 | The same. |
| 16-19 | Leaves out Earth: "**Mercury**, then **Mars** (between Earth and Moon), followed by **Venus**". |
| 20-23 | Four planets, "in order from Earth's perspective (North Summer Planet)": Mars, Venus, Jupiter and Neptune. |
| 24-27 | Calls them "the seven planets of the solar system" and starts with Jupiter. |
| 28-31 | The right order, in a mix of English and Chinese. |

All 108 answers are in [prune_answers.md](../bench/results/prune_answers.md).

## What the scan shows

- **The first block can't go.** Without layers 0 to 3, the model only writes noise.
- **The last block keeps the output in one language.** Without layers 28 to 31, the planets are still in the right order, but the model switches between English and Chinese and often gets stuck repeating a word.
- **Layers 20 to 27 cost the most facts.** The sentences stay fluent, but 17 × 23 becomes 248 or 416, and the Australian government moves to London, "a suburb of Sydney".
- **Layers 4 to 11 matter least, going by these checks.** Blocks 1 and 2 are the only ones that pass all three.

[Lad et al.](https://arxiv.org/abs/2406.19384) found a similar pattern across several model families: removing early or final layers does the most damage, and models cope well with losing middle ones.

## Is the smaller model worth using?

Block 2 was the best candidate. It passed every check, and its answers stayed closer to the original than block 1's did. The model without it was then compared with the full one on file size, memory, speed and 28 [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) questions:

| | Full model (32 layers) | Without layers 8-11 | Change |
|---|---|---|---|
| Model file | 2.55 GiB | 2.30 GiB | −10% |
| GPU memory (16K context) | 3.22 GB | 2.90 GB | −10% |
| Writing speed | 18.0 tok/s | 20.0 tok/s | +11% |
| Prompt reading | 289 tok/s | 332 tok/s | +15% |
| Correct answers, Quick mode | 12 of 28 | 8 of 28 | 9 lost, 5 gained |

It lost a third of its correct answers to save 0.3 GB on a card where the full model already fits. That isn't a trade worth making.

Layer pruning is often followed by a short round of fine-tuning that repairs the damage. [Gromov et al.](https://arxiv.org/abs/2403.17887) removed up to half the layers of some models that way with little loss on question answering. That step is what's missing here, and it's the obvious next experiment.

## Limits

- **The sample is small.** Twelve prompts and three checks show a pattern; they don't prove one. With 28 questions, the drop from 12 to 8 could still be chance (McNemar test, p = 0.42).
- **The checks only look for a word or a number.** Without block 2, the model passes all three while calling Canberra "the nation's largest city". Without block 5, it passes the capital check by saying Sydney first and then correcting itself.
- **The original model isn't perfect either.** Asked for the capital of Australia, it starts with "There is no single capital city for Australia". An odd answer isn't always damage from the edit.
- **Answers stop at 64 tokens**, so a mistake further on wouldn't show.
- **This is one model at one level of compression.** Other models may behave differently.

## Run it again

With the app closed, from the project folder:

```powershell
python -m pip install --no-deps --target tools\pylib gguf   # small library that reads and writes GGUF files
python bench\prune.py scan        # about 25 minutes: removes each block in turn and tests it
python bench\prune.py build 2     # writes the model without block 2 and checks every kept weight
python bench\prune.py compare     # full model vs smaller model: size, memory, speed, 28 questions
```

| Results in `bench/results/` | What's in it |
|---|---|
| `prune_scan.md`, `prune_scan.json` | Scores and speed for each removed block |
| `prune_answers.md`, `prune_answers.json` | Every answer in full |
| `prune_compare.md` | The full model against the smaller one |
| `quick.jsonl`, `quick-lite.jsonl` | Both models' answers to the 28 questions |
