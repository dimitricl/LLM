"""100 random operations (1-99, + - x) asked through the native server's tool loop, greedy.

    python3 scripts/bench_arithmetic.py --model-dir exports/<bundle>/tinyllm-v9

A case passes when the expected number appears in the answer; "expression" counts the cases where
the model sent the asked operation to the calculator.
"""

import argparse
import collections
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native"))

from server import InferenceWorker, load_bundle  # noqa: E402

OPERATIONS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "x": lambda a, b: a * b}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    worker = InferenceWorker(lambda: load_bundle(args.model_dir))

    rng = random.Random(7)
    cases = [(rng.randint(1, 99), rng.randint(1, 99), rng.choice("+-x")) for _ in range(100)]
    total, right, sent = collections.Counter(), collections.Counter(), collections.Counter()
    for a, b, op in cases:
        reply = worker.submit(
            messages=[{"role": "user", "content": f"Combien font {a} {op} {b} ?"}],
            temperature=0, top_k=40, top_p=0.9, repetition_penalty=1.0,
            no_repeat_ngram_size=0, max_tokens=60, seed=1,
        )
        expected = re.escape(str(OPERATIONS[op](a, b)))
        calls = reply["tool_calls"]
        total[op] += 1
        right[op] += bool(re.search(rf"(?<![\d.-]){expected}(?!\d|\.\d)", reply["text"]))
        sent[op] += bool(calls) and calls[0]["args"].replace(" ", "") == f"{a}{op.replace('x', '*')}{b}"
    for op in OPERATIONS:
        print(f"  {op}: right {right[op]}/{total[op]} | expression {sent[op]}/{total[op]}")
    print(f"total: right {sum(right.values())}/100 | expression {sum(sent.values())}/100")


if __name__ == "__main__":
    main()
