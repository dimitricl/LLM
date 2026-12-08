# TinyLLM V9 model bundles

Home-made model: 86.5 M parameters, pre-trained from scratch (2 B tokens), 512 tokens of context.
Weights are attached to the GitHub Release `tinyllm-v9-models` (one `.tar.gz` per bundle).
Full-precision `best` checkpoints (pretrain_v9, sft_v9_anneal_a, sft_v9_jarvis2) and the tokenizer are in the Release `tinyllm-v9-checkpoints` (1.5 GB, extract at the repo root with `tar -xzf`). The tokenized pretraining corpus (2.7 GB, split in 2 parts) is in the Release `tinyllm-v9-corpus`: `cat tinyllm-v9-tokenized.tar.gz.part-* | tar -xzf -` at the repo root, check with `SHA256SUMS`.
Unpack one and run `./run.sh` (needs Python >= 3.11 and Apple Silicon; installs MLX locally).

Neutral bench = `scripts/bench_neutral.py` (45 cases, one run, regex scoring). Detailed results:
`docs/V9_RESULTS.md` (section 8) and `docs/JARVIS_V9_V2.md`.

| Bundle | Origin | Format | Size | Neutral bench | Note |
|---|---|---|---|---|---|
| `tinyllm-v9-jarvis2` | `sft_v9_jarvis2` | int8 + fp16 embeddings | 107 MB | **20** (with tools) | Final model: persona, tools, short thinking |
| `tinyllm-v9-jarvis` | `sft_v9_jarvis` | int8 + fp16 embeddings | 107 MB | 21 (with tools) | v1, date tool wrong |
| `tinyllm-v9-lite` | `sft_v9_anneal_a` | int8 + fp16 embeddings | 107 MB | 12 | Short conversation, no tools |
| `tinyllm-v9-tiny` | `sft_v9_anneal_a` | int4 + fp16 embeddings | 71 MB | 9 | Smallest, lower quality |
| `tinyllm-v9-air` | `sft_v9_anneal_a` | int8 (fp32 embeddings) | 143 MB | not measured | First standalone bundle |
| `tinyllm-v9-int8` | `sft_v9_anneal_a` | int8 (fp32 embeddings) | 143 MB | not measured | Raw export, no server |
| `tinyllm-v9-int4` | `sft_v9_anneal_a` | int4 (fp32 embeddings) | 107 MB | not measured (21-case regression 90/105) | Raw export, no server |
| `tinyllm-v9-conv` | `sft_v9_conv` step 3000 | int8 + fp16 embeddings | 107 MB | 11 | Negative result: loses short reflexes |

Known limits: no reliable factual knowledge, the `<think>` format does not generalize to rephrased
problems (41/63 on seen wording, 6 to 10/63 otherwise), unreliable arithmetic even with the calculator
(31/100, `scripts/bench_arithmetic.py`), MLX server RAM about 270 MB once in use (see below; the native
engine in `native/` peaks around 42 MB).

## `tinyllm-v9-jarvis4-native` (test build, GitHub pre-release of the same name)

Jarvis 4 (multi-turn conversation) packaged with the native engine: no MLX, any Python 3, `./run.sh`.
Conversation judge 29/38 (Jarvis 2: 8/38), neutral bench with tools 24/22/23 (20/19/20), chat
regression 14/21 (18/21, **failed criterion**), 43 MB peak on a Mac mini M4. Details and defects:
`docs/JARVIS_V9_V4.md`.

## `tinyllm-v9-jarvis2`: speed and memory (2026-12-08)

Speed: `.venv/bin/python bench.py` (shipped in the bundle; repo version:
`scripts/bench.py --model <bundle>/tinyllm-v9`): 200 greedy tokens, end-of-sequence
ignored, 10 runs after one warm-up, model only (no server overhead).

| Machine | Median tok/s |
|---|---|
| Mac mini M4 (16 GB) | 400 and 432 (two separate series, the second with `scripts/bench.py`) |
| MacBook Air M3 | 290 and 361 (two separate series) |

Memory: server process, macOS `footprint` (physical footprint, as in Activity Monitor).

| State | M3 | M4 |
|---|---|---|
| Just started (weights not loaded yet: MLX is lazy) | 51 MB | 51 MB |
| After 20 requests | 269 MB (peak 272) | 277 MB (peak 279) |
| After 200 requests | 264 MB (peak 272) | 279 MB (peak 280) |

MLX arrays alone, during a 200-token generation on the M3: 112 MB peak.
