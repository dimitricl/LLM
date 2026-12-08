#!/usr/bin/env python3
"""Does the model hold a fact, and does it say it?

For each fact: (a) multiple choice by log-likelihood (right answer against three wrong
ones, chance 25 %), (b) greedy free answer containing the right word. The "no context"
line scores the same options after a neutral prefix: it is what word frequency alone gives.

    PYTHONPATH=src exports/tinyllm-v9-jarvis2/.venv/bin/python scripts/probe_knowledge.py \
        --base ~/backups/tinyllm/pretrain_v9_best --chat ~/backups/tinyllm/sft_v9_jarvis2_best
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from tinyllm.config import ModelConfig
from tinyllm.model import TinyLM
from tinyllm.tokenizer import TokenizerWrapper

# (question, completion prefix, right answer, three wrong answers)
FACTS = [
    ("Quelle est la capitale de la France ?", "La capitale de la France est", "Paris", "Lyon|Marseille|Bordeaux"),
    ("Quelle est la capitale de l'Italie ?", "La capitale de l'Italie est", "Rome", "Milan|Naples|Venise"),
    ("Quelle est la capitale de l'Espagne ?", "La capitale de l'Espagne est", "Madrid", "Barcelone|Séville|Valence"),
    ("Quelle est la capitale de l'Allemagne ?", "La capitale de l'Allemagne est", "Berlin", "Munich|Hambourg|Francfort"),
    ("Quelle est la capitale du Japon ?", "La capitale du Japon est", "Tokyo", "Kyoto|Osaka|Nagoya"),
    ("Quelle est la capitale de l'Australie ?", "La capitale de l'Australie est", "Canberra", "Sydney|Melbourne|Perth"),
    ("Quelle est la capitale du Canada ?", "La capitale du Canada est", "Ottawa", "Toronto|Montréal|Vancouver"),
    ("Quelle est la capitale du Portugal ?", "La capitale du Portugal est", "Lisbonne", "Porto|Madrid|Faro"),
    ("Quelle est la capitale de la Russie ?", "La capitale de la Russie est", "Moscou", "Kiev|Minsk|Varsovie"),
    ("Quelle est la capitale de l'Égypte ?", "La capitale de l'Égypte est", "Le Caire", "Alexandrie|Louxor|Tunis"),
    ("Sur quel continent se trouve le Brésil ?", "Le Brésil se trouve en", "Amérique du Sud", "Afrique|Asie|Europe"),
    ("Sur quel continent se trouve le Kenya ?", "Le Kenya se trouve en", "Afrique", "Asie|Europe|Océanie"),
    ("Quel fleuve traverse Paris ?", "Paris est traversée par la", "Seine", "Loire|Garonne|Marne"),
    ("Quelle est la plus haute montagne du monde ?", "La plus haute montagne du monde est le", "mont Everest", "mont Blanc|Kilimandjaro|mont Fuji"),
    ("Quel est le plus grand océan ?", "Le plus grand océan est l'océan", "Pacifique", "Atlantique|Indien|Arctique"),
    ("Quelle planète est la plus proche du Soleil ?", "La planète la plus proche du Soleil est", "Mercure", "Vénus|Mars|Jupiter"),
    ("Quelle est la plus grosse planète du système solaire ?", "La plus grosse planète du système solaire est", "Jupiter", "Saturne|Neptune|Mars"),
    ("Quelle planète appelle-t-on la planète rouge ?", "La planète rouge est", "Mars", "Vénus|Saturne|Mercure"),
    ("Quel gaz les plantes absorbent-elles ?", "Les plantes absorbent le", "dioxyde de carbone", "méthane|diazote|hélium"),
    ("Quelle est la formule chimique de l'eau ?", "La formule chimique de l'eau est", "H2O", "CO2|O2|NaCl"),
    ("Quel est le symbole chimique de l'or ?", "Le symbole chimique de l'or est", "Au", "Ag|Fe|Or"),
    ("Combien de pattes a une araignée ?", "Une araignée a", "huit pattes", "six pattes|dix pattes|quatre pattes"),
    ("Combien de jours compte une année bissextile ?", "Une année bissextile compte", "366", "365|364|360"),
    ("À quelle température l'eau bout-elle ?", "L'eau bout à", "100 degrés", "50 degrés|200 degrés|10 degrés"),
    ("En quelle année a eu lieu la Révolution française ?", "La Révolution française a commencé en", "1789", "1815|1692|1914"),
    ("En quelle année a commencé la Première Guerre mondiale ?", "La Première Guerre mondiale a commencé en", "1914", "1939|1870|1905"),
    ("En quelle année s'est terminée la Seconde Guerre mondiale ?", "La Seconde Guerre mondiale s'est terminée en", "1945", "1918|1950|1939"),
    ("En quelle année l'homme a-t-il marché sur la Lune ?", "L'homme a marché sur la Lune en", "1969", "1957|1981|1945"),
    ("Qui a peint la Joconde ?", "La Joconde a été peinte par", "Léonard de Vinci", "Michel-Ange|Picasso|Claude Monet"),
    ("Qui a écrit Les Misérables ?", "Les Misérables a été écrit par", "Victor Hugo", "Émile Zola|Balzac|Molière"),
    ("Qui a écrit Roméo et Juliette ?", "Roméo et Juliette a été écrit par", "Shakespeare", "Molière|Dante|Goethe"),
    ("Qui a développé la théorie de la relativité ?", "La théorie de la relativité a été développée par", "Einstein", "Newton|Darwin|Pasteur"),
    ("Qui a découvert la pénicilline ?", "La pénicilline a été découverte par", "Fleming", "Pasteur|Curie|Darwin"),
    ("Quelle est la monnaie du Japon ?", "La monnaie du Japon est le", "yen", "yuan|won|dollar"),
    ("Quelle langue parle-t-on au Brésil ?", "Au Brésil, on parle le", "portugais", "espagnol|français|anglais"),
    ("Quel organe pompe le sang ?", "Le sang est pompé par le", "cœur", "foie|poumon|rein"),
    ("Quel animal est le plus grand mammifère ?", "Le plus grand mammifère est la", "baleine bleue", "girafe|vache|panthère"),
    ("De quelle couleur obtient-on en mélangeant le bleu et le jaune ?", "En mélangeant le bleu et le jaune, on obtient du", "vert", "rouge|violet|noir"),
    ("Dans quel pays se trouvent les pyramides de Gizeh ?", "Les pyramides de Gizeh se trouvent en", "Égypte", "Grèce|Inde|Chine"),
    ("Quel est le contraire de chaud ?", "Le contraire de chaud est", "froid", "tiède|grand|sec"),
]


ARCHITECTURE = Path(__file__).resolve().parents[1] / "exports/tinyllm-v9-jarvis2/tinyllm-v9/config.json"


def load(directory: Path) -> TinyLM:
    model = TinyLM(ModelConfig(**json.loads(ARCHITECTURE.read_text())["model"]))
    model.load_weights(str(directory / "model.safetensors"))
    mx.eval(model.parameters())
    return model


def log_likelihood(model, prefix: list[int], continuation: list[int]) -> float:
    ids = prefix + continuation
    logits = model(mx.array([ids[:-1]]))[0]
    logp = nn.log_softmax(logits[len(prefix) - 1 :], axis=-1)
    picked = mx.take_along_axis(logp, mx.array(continuation)[:, None], axis=1)
    return float(picked.sum())


def greedy(model, prefix: list[int], tok, n: int = 30) -> str:
    cache = model.make_cache()
    logits = model(mx.array([prefix]), cache=cache)[0, -1]
    out = []
    for _ in range(n):
        token = int(mx.argmax(logits))
        if token in (tok.eos_id, tok.user_id):
            break
        out.append(token)
        logits = model(mx.array([[token]]), cache=cache)[0, -1]
    return tok.decode(out)


def probe(model, tok, mode: str) -> tuple[int, int | None, list]:
    chosen, said, rows = 0, 0, []
    for question, completion, right, wrong in FACTS:
        if mode == "chat":
            prefix = [tok.user_id, *tok.encode(question), tok.assistant_id]
            lead = ""
        elif mode == "completion":
            prefix = tok.encode(completion)
            lead = " "
        else:  # no context
            prefix = tok.encode("La réponse est")
            lead = " "
        options = [right, *wrong.split("|")]
        scores = [log_likelihood(model, prefix, tok.encode(lead + o)) for o in options]
        ok = scores.index(max(scores)) == 0
        chosen += ok
        answer = None
        if mode != "none":
            answer = greedy(model, prefix, tok)
            said += right.lower() in answer.lower()
        rows.append((question, right, ok, answer))
    return chosen, said if mode != "none" else None, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="pretrained checkpoint directory")
    parser.add_argument("--chat", type=Path, required=True, help="fine-tuned checkpoint directory")
    parser.add_argument("--tokenizer", type=Path, default=Path("~/backups/tinyllm/tokenizer_v9.json"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    tok = TokenizerWrapper(args.tokenizer.expanduser())
    models = {"pretrained": load(args.base.expanduser()), "fine-tuned": load(args.chat.expanduser())}
    n = len(FACTS)
    runs = [
        ("pretrained", "none"), ("pretrained", "completion"),
        ("fine-tuned", "none"), ("fine-tuned", "completion"), ("fine-tuned", "chat"),
    ]
    for name, mode in runs:
        chosen, said, rows = probe(models[name], tok, mode)
        free = "" if said is None else f" | says it in a free answer {said}/{n}"
        print(f"{name:<11} {mode:<11} picks the right option {chosen}/{n}{free}")
        if args.verbose and mode != "none":
            for question, right, ok, answer in rows:
                print(f"    [{'x' if ok else ' '}] {right:<20} {answer[:90]!r}")


if __name__ == "__main__":
    main()
