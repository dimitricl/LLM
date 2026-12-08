"""Compare the native engine and tokenizer with the MLX / `tokenizers` reference.

Needs an environment with mlx and tokenizers, e.g. from the repository root:

    PYTHONPATH=src:native:scripts exports/tinyllm-v9-jarvis2/.venv/bin/python native/check_parity.py
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from bench_cases import CASES
from engine import Engine
from tinyllm.quantize import load_model
from tinyllm.sample import apply_no_repeat_ngram_mask, apply_repetition_penalty, filter_logits
from tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


def corpus() -> list[str]:
    texts = []
    for case in CASES:
        texts.append(case.prompt)
        texts += [content for _, content in case.context]
    for folder in ("data/eval", "datasets"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix in (".jsonl", ".json", ".txt", ".md"):
                texts += path.read_text(encoding="utf-8", errors="ignore").splitlines()[:3000]
    for path in sorted((ROOT / "docs").glob("*.md")):
        texts.append(path.read_text(encoding="utf-8"))
    texts += [
        "", " ", "   ", "\n\n\t ", "été à Noël", "Œuvre œ Ÿ Ǆ ﬁ ½ ² ⅻ ٣ 三",
        "<|user|>salut<|assistant|>", "<tool>calc((12+8)*3)</tool><result>60</result>",
        "Ġģ Ġ", "a\x1cb\x85c\xa0d　e​f", "🙂 👨‍👩‍👧 ½€ £ — « » …", "x" * 600,
    ]
    rng = random.Random(0)
    alphabet = "abcdefgé è ç À Œ œ 0123456789 .,;:!?'\"-()<>|/\n\t\xa0Ġ中あ한ا🙂́‍_€"
    texts += ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 80))) for _ in range(5000)]
    return texts


def check_tokenizer(reference, native) -> None:
    texts = corpus()
    bad = []
    for text in texts:
        expected = reference.encode(text)
        got = native.encode(text)
        if expected != got or reference.decode(expected) != native.decode(got):
            bad.append(text)
    print(f"tokenizer: {len(texts) - len(bad)}/{len(texts)} texts identical (encode and decode)")
    for text in bad[:5]:
        print("   differs:", repr(text[:80]), reference.encode(text)[:12], native.encode(text)[:12])


def mlx_logits(model, ids) -> np.ndarray:
    out = model(mx.array([ids], dtype=mx.int32), cache=model.make_cache())[0]
    return np.array(out.astype(mx.float32))


def mlx_greedy(model, prompt, n) -> list[int]:
    cache = model.make_cache()
    logits = model(mx.array([prompt], dtype=mx.int32), cache=cache)[0, -1]
    out = []
    for _ in range(n):
        token = int(mx.argmax(logits).item())
        out.append(token)
        logits = model(mx.array([[token]], dtype=mx.int32), cache=cache)[0, -1]
    return out


def compare(name, reference, other) -> None:
    diff = np.abs(reference - other)
    top1 = (reference.argmax(-1) == other.argmax(-1)).mean()
    top5 = np.mean([
        len(set(np.argsort(a)[-5:]) & set(np.argsort(b)[-5:])) / 5 for a, b in zip(reference, other)
    ])
    p = np.exp(reference - reference.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    q = np.exp(other - other.max(-1, keepdims=True))
    q /= q.sum(-1, keepdims=True)
    kl = np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)), -1)
    print(f"  {name:<22} |diff| mean {diff.mean():.4f}  p99.9 {np.quantile(diff, 0.999):.4f}  "
          f"max {diff.max():.3f}  top1 {top1:.2%}  top5 {top5:.2%}  KL mean {kl.mean():.2e}")


def check_sampling(engine, tokenizer, draws=40_000) -> None:
    """The native sampler must follow the distribution built by the Python filters."""
    ids = [tokenizer.user_id, *tokenizer.encode("Raconte une histoire de bateau."), tokenizer.assistant_id]
    history = ids + ids  # repeated n-grams, so the penalty and the mask both act
    engine.reset(seed=7)
    engine.eval(ids)
    for temperature, top_k, top_p, penalty, ngram in (
        (0.5, 40, 0.9, 1.05, 4), (1.0, 5, 1.0, 1.0, 0), (1.3, 0, 0.8, 1.15, 3), (2.0, 50, 0.99, 1.3, 2),
    ):
        logits = mx.array(engine.logits())
        logits = apply_repetition_penalty(logits, history, penalty)
        if ngram:
            logits = apply_no_repeat_ngram_mask(logits, history, n=ngram)
        expected = np.array(mx.softmax(filter_logits(logits / temperature, top_k, top_p)))
        counts = np.zeros_like(expected)
        for _ in range(draws):
            counts[engine.sample(history, temperature, top_k, top_p, penalty, ngram)] += 1
        assert counts[expected == 0].sum() == 0, "sampled a filtered token"
        probabilities = expected.astype(np.float64) / expected.astype(np.float64).sum()
        ideal = np.random.default_rng(0).multinomial(draws, probabilities, size=200)
        limit = float(np.quantile(0.5 * np.abs(ideal / draws - probabilities).sum(-1), 0.99))
        distance = float(0.5 * np.abs(counts / draws - probabilities).sum())
        print(f"sampling T={temperature} k={top_k} p={top_p}: {int((expected > 0).sum())} candidates, "
              f"total variation {distance:.4f} (99% of ideal samplers below {limit:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "exports/tinyllm-v9-jarvis2/tinyllm-v9"))
    parser.add_argument("--sequences", type=int, default=12)
    args = parser.parse_args()

    model, reference_tok = load_model(args.model)
    native_tok = Tokenizer(Path(args.model) / "tokenizer.json")
    check_tokenizer(reference_tok, native_tok)

    wide, _ = load_model(args.model)
    wide.update(tree_map(lambda a: a.astype(mx.float32) if a.dtype == mx.float16 else a, wide.parameters()))
    engine = Engine(args.model)
    check_sampling(engine, reference_tok)

    prompts = [case.prompt for case in CASES][:: max(1, len(CASES) // args.sequences)][: args.sequences]
    all_ref, all_wide, all_native, block_gap = [], [], [], 0.0
    same_runs, first_gaps, tokens_total, tokens_same = 0, [], 0, 0
    for index, prompt in enumerate(prompts):
        ids = [reference_tok.user_id, *reference_tok.encode(prompt), reference_tok.assistant_id]
        length = 500 if index == 0 else 100  # one sequence fills the context window
        generated = mlx_greedy(model, ids, length - len(ids))
        sequence = ids + generated

        all_ref.append(mlx_logits(model, sequence))
        all_wide.append(mlx_logits(wide, sequence))
        engine.reset()
        rows = []
        for token in sequence:
            engine.eval([token])
            rows.append(engine.logits())
        all_native.append(np.array(rows, dtype=np.float32))
        engine.reset()
        engine.eval(sequence)  # block path must agree with token by token
        block_gap = max(block_gap, float(np.abs(np.array(engine.logits()) - rows[-1]).max()))

        engine.reset()
        engine.eval(ids)
        free = []
        for _ in range(len(generated)):
            token = engine.sample(ids + free)
            free.append(token)
            engine.eval([token])
        tokens_total += len(generated)
        diverge = next((i for i, (a, b) in enumerate(zip(generated, free)) if a != b), None)
        if diverge is None:
            same_runs += 1
            tokens_same += len(generated)
        else:
            tokens_same += diverge
            row = all_ref[-1][len(ids) + diverge - 1]
            first_gaps.append(float(row[generated[diverge]] - row[free[diverge]]))

    ref, wide_all, native = map(np.concatenate, (all_ref, all_wide, all_native))
    print(f"logits over {len(ref)} positions, {len(prompts)} sequences:")
    compare("MLX fp16 vs MLX fp32", ref, wide_all)
    compare("native vs MLX fp16", ref, native)
    compare("native vs MLX fp32", wide_all, native)
    print(f"block vs token-by-token (native): max |diff| {block_gap:.4f}")
    print(f"greedy free run: {same_runs}/{len(prompts)} sequences identical, "
          f"{tokens_same}/{tokens_total} tokens before first divergence")
    if first_gaps:
        print("  MLX logit margin at each first divergence:", json.dumps([round(g, 4) for g in first_gaps]))


if __name__ == "__main__":
    main()
