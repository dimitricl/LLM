#!/usr/bin/env python3
"""Jarvis v3 SFT mix: factual questions answered directly, fewer tool rows, no generic refusal.

Facts used for evaluation (probe_knowledge.py, bench_cases.py) are held out.

    .venv/bin/python scripts/build_jarvis_v9_facts.py --output-dir data/sft/packed_v9_jarvis3
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]

import build_annealing_v8 as anneal  # noqa: E402
from bench_cases import CASES  # noqa: E402
from build_jarvis_v9 import is_stale, load_rows  # noqa: E402
from probe_knowledge import FACTS  # noqa: E402

from tinyllm.sft_data import prepare  # noqa: E402

FACT_QUESTION = re.compile(
    r"^(qui|quel|quelle|quels|quelles|où|quand|combien|en quelle|comment s'appelle|qu'est-ce|"
    r"que |c'est quoi|dans quel|à quel|de quel|pourquoi|sur quel)",
    re.IGNORECASE,
)
UNWANTED_ANSWER = re.compile(
    r"en tant qu'(ia|intelligence)|en tant que (mod[eè]le|assistant)|je n'ai pas|je ne (sais|peux)|"
    r"URL_\d|subreddit",
    re.IGNORECASE,
)
STOPWORDS = set(
    "a au aux avec ce ces dans de des du elle en est et il la le les leur on ou par pas plus pour "
    "qu que quel quelle quels quelles qui sa se ses son sur t un une y quoi comment combien quand "
    "lieu appelle trouve trouvent monde annee".split()
)


def words(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return {w for w in re.findall(r"[a-z0-9]+", plain) if len(w) > 1 and w not in STOPWORDS}


KNOWLEDGE = ("factuel", "raisonnement", "faits")
EVALUATED = [question for question, *_ in FACTS] + [
    case.prompt for case in CASES if case.category.startswith(KNOWLEDGE)
]
HELD_OUT = [words(q) for q in EVALUATED if len(words(q)) >= 2]
HELD_OUT_EXACT = {frozenset(words(q)) for q in EVALUATED}


def is_held_out(messages: list[dict]) -> bool:
    for message in messages:
        if message["role"] != "user":
            continue
        asked = words(message["content"])
        if frozenset(asked) in HELD_OUT_EXACT or any(key <= asked for key in HELD_OUT):
            return True
    return False


def factual_rows(path: Path) -> tuple[list[list[dict]], list[list[dict]]]:
    """Split short single-turn French rows into factual questions and other requests."""
    facts, other = [], []
    for messages in load_rows(path):
        if len(messages) != 2:
            continue
        question, answer = messages[0]["content"].strip(), messages[1]["content"].strip()
        if len(question) > 200 or not 15 <= len(answer) <= 450 or UNWANTED_ANSWER.search(answer):
            continue
        if not answer.endswith((".", "!", "?", "»")):
            continue
        (facts if FACT_QUESTION.match(question) else other).append(messages)
    return facts, other


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "data/v8/tokenizer.json")
    parser.add_argument("--general", type=Path, default=ROOT / "data/sft/downloaded/raw/general_fr.jsonl")
    parser.add_argument("--other-count", type=int, default=2000)
    parser.add_argument("--tools-count", type=int, default=1500)
    parser.add_argument("--reasoning-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    anneal.configure_profile("v4")
    reflexes = anneal.generate_intent_examples(rng)
    reflexes += anneal.generate_multiturn(rng, 500)
    reflexes += anneal.load_seed(ROOT / "data/sft/downloaded/raw/conversational_seed.jsonl")
    generic = set(anneal.NEUTRAL_UNKNOWN_REPLIES)
    reflexes = [
        c for c in reflexes
        if not is_stale(c) and not any(m["content"] in generic for m in c)
    ]

    facts, other = factual_rows(args.general)
    rng.shuffle(other)
    persona = list(
        {json.dumps(c, ensure_ascii=False): c for c in load_rows(ROOT / "datasets/persona_jarvis_v1.jsonl")}.values()
    )
    tools = load_rows(ROOT / "datasets/tools_v2.jsonl")
    reasoning = load_rows(ROOT / "datasets/reasoning_v1.jsonl")
    rng.shuffle(tools)
    rng.shuffle(reasoning)

    parts = {
        "reflexes": reflexes,
        "facts": facts,
        "other": other[: args.other_count],
        "persona": persona,
        "tools": tools[: args.tools_count],
        "reasoning": reasoning[: args.reasoning_count],
    }
    conversations = []
    for name, rows in parts.items():
        # Only the knowledge sources can leak an evaluated fact.
        kept = [c for c in rows if name not in ("facts", "other") or not is_held_out(c)]
        print(f"{name:<10} {len(kept):>6} (held out: {len(rows) - len(kept)})")
        conversations += kept
    rng.shuffle(conversations)
    print(f"total      {len(conversations):>6}")

    staging = args.output_dir.parent / f".{args.output_dir.name}.src"
    staging.mkdir(parents=True, exist_ok=True)
    source = staging / "jarvis.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for messages in conversations:
            handle.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    try:
        metadata = prepare(
            input_paths=[source], tokenizer_path=args.tokenizer, output_dir=args.output_dir,
            context_len=512, val_frac=0.05, test_frac=0.0, min_assistant_chars=2,
            max_question_tokens=256, min_response_context=64, min_history_context=32,
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(json.dumps(metadata["splits"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
