# Model files

The weights aren't in this repository, because GitHub doesn't accept files over 100 MB. Download them (2.7 GB) into this folder. From the project folder:

```powershell
curl.exe -L -o models\Qwen3.5-4B-Q4_K_M.gguf https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
```

| File | What it is |
|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` | The official [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) release as a 4-bit GGUF, quantized by [Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF). Not changed or fine-tuned. SHA-256: `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4` |
| `Modelfile` | The Ollama recipe: a system prompt for friendly, readable answers, Qwen's recommended sampling and a 16K context |
| `LICENSE` | Apache-2.0, the license of the model weights |

To check the download, compare its hash with the one above:

```powershell
Get-FileHash models\Qwen3.5-4B-Q4_K_M.gguf
```

## Use the model without the app

`server.py` sets all of this up by itself. To use the model on its own, you need Ollama 0.30 or newer. Run these in this folder:

```bash
ollama create fourgig -f Modelfile
ollama run fourgig
```

On a 4 GB graphics card, start the Ollama server with these environment variables, so the whole model fits in its memory:

```text
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
LLAMA_ARG_FIT_TARGET=256
```

Or with llama.cpp:

```bash
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --jinja
```

## Sampling settings (recommended by the Qwen team)

| Mode | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| Thinking (the model's default) | 1.0 | 0.95 | 20 | 1.5 |
| Not thinking | 0.7 | 0.8 | 20 | 1.5 |

To turn thinking off for one request in Ollama, send `"think": false`.
