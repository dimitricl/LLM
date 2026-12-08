# Native engine for TinyLLM v9 int8 bundles (Apple Silicon, no MLX)

C/NEON inference on the CPU with the int8 weights mapped read-only, plus a standard-library
Python server (same HTTP API and tools as the bundle server). No third-party dependency.

```bash
native/build.sh
python3 native/server.py                 # --model-dir, --port, --host, --threads
```

| File | Role |
|---|---|
| `engine.c` | model, KV cache, sampling |
| `engine.py` | ctypes binding, safetensors offsets |
| `tokenizer.py` | same ids as `tokenizers`, prompt building |
| `server.py` | HTTP API, tool loop (`src/tinyllm/tools.py`) |
| `check_parity.py` | tokenizer, logits, greedy, sampling against MLX |
| `check_server.py` | answers against the MLX server, memory under load |
| `bench.py` | speed (protocol of `scripts/bench.py`) |

## Measured on a Mac mini M4 (2026-12-08)

| | Native | MLX bundle |
|---|---|---|
| `phys_footprint_peak`, server after 200 mixed requests | 42 MB | 279-280 MB (earlier measure) |
| RSS (includes the mapped weights) | 152 MiB | not measured |
| Generation, 4 threads | 493 tok/s | 426 tok/s |
| 400-token prompt | 380 ms | 27 ms |

Parity: tokenizer identical on 13 496 texts; logits over 1 600 positions at mean |diff| 0.0043
from MLX fp16 (MLX fp16 vs fp32: 0.0044); 50/51 server answers identical in greedy, the other
one an exact tie in MLX.

## Differences with the MLX server

- Repetition penalty and no-repeat n-gram look at the answer only. The MLX server also applies them
  to the prompt, which turned "capitale de l'Italie ?" into an answer about Spain.
- Sampled text (temperature > 0) differs for a given seed: other random generator, same distribution.
- `memory_bytes` is the physical footprint, not RSS.
- Streaming no longer sends `U+FFFD` when an accented character spans two tokens.
- Only int8 bundles with group size 64.
- The weights are clean file pages: not counted in the footprint, but resident while used and
  re-read from disk if macOS evicts them.

## MacBook Air M3 (2026-12-08, `test.sh` of the zip, run by the user)

`phys_footprint_peak` 41 MB after 100 requests, 400 tok/s generation, 434 ms for a 400-token
prompt (MLX bundle on this machine, earlier series: 290 and 361 tok/s, peak 272 MB).

Not tested: macOS versions other than 27.2, long uptime.
