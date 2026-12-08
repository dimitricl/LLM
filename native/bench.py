"""Same protocol as scripts/bench.py: 200 greedy tokens, 10 runs after one warm-up.

    python3 native/bench.py [--threads N]
"""

import argparse
import statistics
import time
from pathlib import Path

from engine import Engine
from tokenizer import Tokenizer, build_prompt


def run(engine, prompt, n_tokens):
    engine.reset()
    engine.eval(prompt)
    history = list(prompt)
    started = time.perf_counter()
    for _ in range(n_tokens):
        token = engine.sample(history)
        history.append(token)
        engine.eval([token])
    return n_tokens / (time.perf_counter() - started)


def main():
    here = Path(__file__).resolve().parent
    default = here / "tinyllm-v9"
    if not default.is_dir():
        default = here.parent / "exports/tinyllm-v9-jarvis2/tinyllm-v9"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=default)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    engine = Engine(args.model, args.threads)
    prompt = build_prompt([], "Raconte-moi une longue histoire.", Tokenizer(args.model / "tokenizer.json"), 256)
    run(engine, prompt, 200)
    speeds = [run(engine, prompt, 200) for _ in range(args.runs)]
    print(f"generation median {statistics.median(speeds):.1f} tok/s (min {min(speeds):.1f}, max {max(speeds):.1f})")
    long_prompt = (prompt * 40)[:400]
    times = []
    for _ in range(5):
        engine.reset()
        started = time.perf_counter()
        engine.eval(long_prompt)
        times.append(time.perf_counter() - started)
    print(f"400-token prompt evaluation median {statistics.median(times) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
