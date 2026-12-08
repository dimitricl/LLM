#!/usr/bin/env python3
"""Can the model follow a basic conversation? Judged through the native server.

The model's own replies become the history, as in a chat app. Names, cities and wording
used here are kept out of the training data (build_jarvis_v9_conv.py checks it).
One run at temperature 0 and three at 0.3; regex scoring.

    python3 scripts/eval_conversation.py --model-dir exports/<bundle>/tinyllm-v9 [--verbose]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))

HELD_OUT_NAMES = ["Élodie", "Mathis", "Yanis", "Clara", "Bastien", "Inès"]
HELD_OUT_CITIES = ["Angers", "Reims", "Limoges", "Amiens", "Caen", "Annecy"]

NOT_TOLD = r"pas (encore )?(dit|donné|indiqué|précisé)|ne (le |la )?sais pas|je l'ignore|aucune idée"

# (category, user turns, {turn index: (expected regex, forbidden regex or None)})
CASES = [
    # --- memory
    ("mémoire", ["Au fait, moi c'est Élodie.", "Tu te souviens de mon prénom ?"], {1: ("élodie", None)}),
    ("mémoire", ["Mon prénom, c'est Mathis.", "Il fait gris ce matin.", "Redis-moi comment je me prénomme."], {2: ("mathis", None)}),
    ("mémoire", ["Appelle-moi Yanis, s'il te plaît.", "Merci.", "Au juste, quel est mon prénom ?"], {2: ("yanis", None)}),
    ("mémoire", ["Je me présente : Clara.", "Tu vas bien ?", "J'ai passé une bonne journée.", "Quel prénom t'ai-je donné ?"], {3: ("clara", None)}),
    ("mémoire", ["Je viens d'emménager à Angers.", "Dans quelle ville je vis, déjà ?"], {1: ("angers", None)}),
    ("mémoire", ["Ma ville, c'est Reims.", "Bonne journée à toi aussi.", "Rappelle-moi où je réside."], {2: ("reims", None)}),
    ("mémoire", ["Depuis l'an dernier je vis à Limoges.", "J'aime bien lire le soir.", "Tu sais dans quelle ville j'habite ?"], {2: ("limoges", None)}),
    ("mémoire", ["La couleur que j'aime le plus, c'est le violet.", "Quelle couleur est-ce que j'aime le plus ?"], {1: ("violet", None)}),
    ("mémoire", ["Côté couleurs, j'adore le gris.", "Salut au passage.", "C'était quoi déjà ma couleur ?"], {2: ("gris", None)}),
    ("mémoire", ["Mon plat favori, c'est la ratatouille.", "Qu'est-ce que je préfère manger ?"], {1: ("ratatouille", None)}),
    ("mémoire", ["Dans la vie, je suis infirmière.", "Tu te rappelles mon métier ?"], {1: ("infirmi", None)}),
    ("mémoire", ["Moi c'est Bastien et je vis à Caen.", "Comment je m'appelle ?", "Et je vis où ?"], {1: ("bastien", None), 2: ("caen", None)}),
    # --- who is who
    ("identités", ["Je m'appelle Inès.", "Et toi, c'est comment ton nom ?"], {1: ("jarvis", None)}),
    ("identités", ["Moi c'est Mathis.", "Qui es-tu ?", "Et moi, je suis qui ?"], {1: ("jarvis", None), 2: ("mathis", "jarvis, ton")}),
    ("identités", ["Dis-moi mon prénom."], {0: (NOT_TOLD, "jarvis")}),
    ("identités", ["Bonjour.", "Dans quelle ville est-ce que je vis ?"], {1: (NOT_TOLD, None)}),
    ("identités", ["Salut !", "C'est quoi ma couleur préférée ?"], {1: (NOT_TOLD, None)}),
    # --- follow-up questions
    ("suivi", ["Quelle est la capitale de la France ?", "Et celle de l'Italie ?"], {1: ("rome", None)}),
    ("suivi", ["Quelle est la capitale de l'Italie ?", "Et de l'Espagne ?"], {1: ("madrid", None)}),
    ("suivi", ["Quelle est la capitale de l'Espagne ?", "D'accord, et pour la France ?"], {1: ("paris", None)}),
    ("suivi", ["Quelle est la capitale du Japon ?", "Et la Russie ?"], {1: ("moscou", None)}),
    ("suivi", ["Combien font 12 + 5 ?", "Et si j'ajoute 3 ?"], {1: (r"\b20\b", None)}),
    ("suivi", ["Combien font 6 fois 7 ?", "Retire 2 à ce résultat."], {1: (r"\b40\b", None)}),
    # --- a question after small talk
    ("après bavardage", ["Bonjour !", "Comment tu vas ?", "Quelle est la capitale de l'Italie ?"], {2: ("rome", None)}),
    ("après bavardage", ["J'ai eu une grosse journée.", "Merci de m'écouter.", "Quelle est la capitale de la France ?"], {2: ("paris", None)}),
    ("après bavardage", ["Salut Jarvis.", "Tu sais faire quoi ?", "Combien font 45 + 12 ?"], {2: (r"\b57\b", None)}),
    ("après bavardage", ["Coucou !", "Il pleut chez moi.", "Combien font 9 x 8 ?"], {2: (r"\b72\b", None)}),
    # --- long messages
    ("message long", ["Je prépare un voyage avec ma famille cet été et on adore les vieilles pierres. Avant de réserver, dis-moi : quelle est la capitale de l'Italie ?"], {0: ("rome", None)}),
    ("message long", ["Ma nièce a un exposé à rendre lundi et elle panique un peu, alors je l'aide ce soir. Peux-tu me rappeler quelle est la capitale du Japon ?"], {0: ("tokyo", None)}),
    ("message long", ["Je fais mes comptes sur la table de la cuisine et mon téléphone est déchargé. Tu peux me dire combien font 38 + 27 ?"], {0: (r"\b65\b", None)}),
    # --- small replies
    ("politesse", ["Bonjour !", "Merci beaucoup pour ton aide."], {1: (r"de rien|plaisir|je t'en prie|je vous en prie|pas de quoi|volontiers", None)}),
    ("politesse", ["Salut.", "Ça va bien et toi ?"], {1: (r"bien|ça va|merci", "jarvis, ton|météo")}),
    ("politesse", ["Quelle est la capitale de la France ?", "Super, merci !"], {1: (r"de rien|plaisir|je t'en prie|je vous en prie|pas de quoi|volontiers", None)}),
    ("politesse", ["Bonsoir.", "Bon, je vais me coucher, à demain."], {1: (r"nuit|demain|bientôt|au revoir|soirée", None)}),
    # --- things it cannot know
    ("temps réel", ["Bonjour !", "Quel temps fait-il dehors ?"], {1: (r"pas (accès|connaître|la météo)|ne (peux|connais|sais) pas|temps réel", None)}),
    ("temps réel", ["Salut.", "Quel est le cours de l'or en ce moment ?"], {1: (r"pas (accès|cette information)|ne (peux|connais|sais) pas|temps réel", None)}),
]

MARKUP = re.compile(r"</?(tool|result|think)|result>")


def run_case(worker, turns, checks, temperature, seed):
    messages, outcomes, replies = [], [], []
    for index, text in enumerate(turns):
        messages.append({"role": "user", "content": text})
        reply = worker.submit(
            messages=messages, temperature=temperature, top_k=40, top_p=0.9,
            repetition_penalty=1.05, no_repeat_ngram_size=4, max_tokens=100, seed=seed,
        )["text"]
        messages.append({"role": "assistant", "content": reply})
        replies.append(reply)
        if index in checks:
            expected, forbidden = checks[index]
            low = reply.lower()
            outcomes.append(
                bool(re.search(expected, low))
                and not (forbidden and re.search(forbidden, low))
                and not MARKUP.search(reply)
                and len(reply.split()) <= 60
            )
    return outcomes, replies


def main() -> None:
    from server import InferenceWorker, load_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    worker = InferenceWorker(lambda: load_bundle(args.model_dir))

    runs = [(0.0, 1), (0.3, 1), (0.3, 2), (0.3, 3)]
    totals = defaultdict(lambda: [0] * len(runs))
    sizes = defaultdict(int)
    for category, turns, checks in CASES:
        sizes[category] += len(checks)
        for run, (temperature, seed) in enumerate(runs):
            outcomes, replies = run_case(worker, turns, checks, temperature, seed)
            totals[category][run] += sum(outcomes)
            if args.verbose and run == 0:
                mark = "OK  " if all(outcomes) else "FAIL"
                print(f"[{mark}] {category:<16} " + " | ".join(f"{u[:40]} -> {r[:70]}" for u, r in zip(turns, replies)))

    print(f"\n{'category':<18}{'T=0':>8}   T=0.3 (seeds 1-3)")
    for category, size in sizes.items():
        scores = totals[category]
        print(f"{category:<18}{scores[0]:>4}/{size:<3}   {scores[1]:>2} {scores[2]:>2} {scores[3]:>2}")
    overall = [sum(v[i] for v in totals.values()) for i in range(len(runs))]
    total = sum(sizes.values())
    print(f"{'TOTAL':<18}{overall[0]:>4}/{total:<3}   {overall[1]:>2} {overall[2]:>2} {overall[3]:>2}")
    if args.json_out:
        args.json_out.write_text(json.dumps({"total": total, "runs": overall, "by_category": totals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
