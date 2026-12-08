# TinyLLM V9 Jarvis 4: multi-turn conversation (2026-12-08)

**Test build, not a replacement for Jarvis 2**: it follows a conversation much better, but fails one
of the five criteria fixed before training (regression 14/21, bar 17).

## Training

SFT from `runs/sft_v9_anneal_a` (best), 2 400 steps, lr 1e-5, replay 0.10, 320-token windows,
Mac mini M4, about 1 h 40, val_loss 1.163 (1.166 at step 1 800). Data: 27 153 conversations, about a
third multi-turn (`scripts/build_jarvis_v9_conv.py`). Run: `scripts/run_jarvis_v4.sh`.
Same architecture, tokenizer and size as Jarvis 2: 86.5 M parameters, int8 + fp16 embeddings.

## Pass criteria

| Criterion | Bar | Jarvis 2 | Jarvis 4 | Verdict |
|---|---|---|---|---|
| Conversation judge, T=0 (`scripts/eval_conversation.py`) | 22/38 | 8/38 | 29/38 | pass |
| Neutral bench with tools, calcul (seeds 1-3) | 6/8 on 2 seeds | 6-7 | 7, 6, 7 | pass |
| Neutral bench with tools, ignorance | 3/4 on 2 seeds | 3-4 | 3, 3, 3 | pass |
| Facts said in chat (`scripts/probe_knowledge.py`) | 8/40 | 2/40 | 10/40 | pass |
| Chat regression (`scripts/chat_regression.py`) | 17/21 | 18/21 | 14/21 | **fail** |

Neutral bench totals with tools, seeds 1-3: 24, 22, 23 /45 (Jarvis 2: 20, 19, 20).

Judge by category (Jarvis 4, T=0): memory 11/13, identities 3/6, follow-up 4/6, after small talk
4/4, long message 2/3, politeness 3/4, real time 2/2. At T=0.3, seeds 1-3: 25, 28, 30 /38.

The judge is optimistic: it checks keywords in the final turn only (some passing conversations
contain absurd earlier turns), and the same author wrote the training data and the judge (other names
and sentences, same kind of situations).

Regression failures: three cases also fail on Jarvis 2; the two arithmetic cases run without the
calculator, so the model invents the result. Counting those two as passes would still give 16/21.

## Known defects

- Arithmetic: 44/100 random operations right (Jarvis 2: 31/100), `scripts/bench_arithmetic.py`. The
  model sends the asked operation to the calculator in 63/100 cases only (53/100), e.g. `1+1` can
  become `calc(1+11)`. The neutral bench (8 cases) did not show it. Hypothesis, not tested: the BPE
  tokenizer splits a number differently in the question and in the call (`45` vs `4` `5)`).
- "Capitale de l'Italie ?" answers Milan (5/5 at default settings).
- "Quelle heure est-il ?" answers about the weather (the date question works).
- Chained sums ("et si j'ajoute 3 ?") are often wrong.
- Sometimes invents what the user never said, or mixes up the user and itself.

## Native engine with this model (Mac mini M4, macOS 27.2.1, packaged zip)

| Measure | Value |
|---|---|
| `phys_footprint_peak`, server after 100 requests (`test.sh`) | 43 MB |
| Generation, 200 greedy tokens, median of 10 | 400-408 tok/s |
| 400-token prompt | 404-406 ms |

Jarvis 2 measured in the same session runs at the same speed (406 tok/s, 405 ms). The 493 tok/s of
`native/README.md` is an earlier session on the same Mac; cause of the gap not established.

Parity with MLX (`native/check_parity.py --model`): tokenizer 13 496/13 496; logits over 1 600
positions, mean |diff| 0.0034 from MLX fp16 (MLX fp16 vs fp32: 0.0033); greedy free run identical on
8/12 sequences, each first divergence on a near tie (MLX logit margin at most 0.0078).

## Download

GitHub pre-release `tinyllm-v9-jarvis4-native`: `tinyllm-v9-jarvis4-native.zip` (97 MB), SHA-256
`d849b9a7d504a2b34e184360b2b8c05bc8d29b95c95836125e6009e39345796f`. The full-precision checkpoint is
not published.
