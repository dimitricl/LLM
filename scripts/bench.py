#!/usr/bin/env python3
"""Throughput benchmark: a fixed number of greedy tokens, end-of-sequence ignored.

    .venv/bin/python scripts/bench.py --model exports/tinyllm-v9-jarvis2/tinyllm-v9
    .venv/bin/python scripts/bench.py --model <dir> --tokens 100 --runs 20

No server needed. Same prompt and token count everywhere, so machines compare.
"""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from tinyllm.chat import build_prompt
from tinyllm.quantize import load_model


def run(model, prompt_ids, n_tokens):
    cache = model.make_cache()
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=cache)[0, -1, :]
    mx.eval(logits)
    started = time.perf_counter()
    for _ in range(n_tokens):
        token = mx.argmax(logits).item()  # one CPU/GPU sync per token, like the server
        logits = model(mx.array([[token]], dtype=mx.int32), cache=cache)[0, -1, :]
        mx.eval(logits)
    return n_tokens / (time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="quantized bundle directory")
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    config = json.loads((args.model / "config.json").read_text())["model"]
    prompt_ids = build_prompt([], "Raconte-moi une longue histoire.", tokenizer, 256)
    limit = config["context_len"] - len(prompt_ids)
    if not 0 < args.tokens < limit or args.runs < 1:
        parser.error(f"--tokens must be 1..{limit - 1} and --runs at least 1")

    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    print(f"{chip} | {args.tokens} tokens x {args.runs} runs")

    run(model, prompt_ids, args.tokens)  # warm-up, not counted
    speeds = []
    for i in range(args.runs):
        speeds.append(run(model, prompt_ids, args.tokens))
        print(f"  run {i + 1:2d}: {speeds[-1]:6.1f} tok/s")
    print(f"median {statistics.median(speeds):.1f} tok/s (min {min(speeds):.1f}, max {max(speeds):.1f})")


if __name__ == "__main__":
    main()
