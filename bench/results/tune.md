| Setting | Context | On GPU | Read prompt | Write answer | Cold load |
|---|---|---|---|---|---|
| Plain Ollama defaults | 16K | 60% (2.44 of 4.05 GB) | 254.8 tok/s | **12.4 tok/s** | 41.2 s |
| + flash attention + 8-bit KV cache | 16K | 63% (2.41 of 3.84 GB) | 248.9 tok/s | **12.7 tok/s** | 43.1 s |
| + 256 MB safety margin (instead of 1 GB) | 16K | 100% (3.22 of 3.22 GB) | 290.5 tok/s | **18.0 tok/s** | 30.6 s |
| same, 8K context | 8K | 100% (3.03 of 3.03 GB) | 291.4 tok/s | **17.8 tok/s** | 33.6 s |
| same, 32K context | 32K | 76% (3.22 of 4.24 GB) | 270.8 tok/s | **14.6 tok/s** | 35.8 s |
