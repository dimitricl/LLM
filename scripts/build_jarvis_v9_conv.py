#!/usr/bin/env python3
"""Jarvis v4 SFT mix: basic conversation on top of the jarvis3 factual rows.

Adds synthesized multi-turn conversations (remembering what the user said, saying when
it was not told, follow-up questions, calculations in a dialogue, long messages) and
chains real single-turn rows. Brings the tool rows back, drops the <think> rows.
Names, cities and sentences of eval_conversation.py and bench_cases.py are held out.

    .venv/bin/python scripts/build_jarvis_v9_conv.py --output-dir data/sft/packed_v9_jarvis4
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]

import build_annealing_v8 as anneal  # noqa: E402
from bench_cases import CASES  # noqa: E402
from build_jarvis_v9 import is_stale, load_rows  # noqa: E402
from build_jarvis_v9_facts import factual_rows, is_held_out  # noqa: E402
from eval_conversation import CASES as JUDGE  # noqa: E402
from eval_conversation import HELD_OUT_CITIES, HELD_OUT_NAMES  # noqa: E402

from tinyllm.sft_data import prepare  # noqa: E402
from tinyllm.tools import run_tool  # noqa: E402

NAMES = (
    "Paul Marie Julien Sophie Karim Léa Hugo Nadia Thomas Chloé Lucas Emma Nicolas Camille Antoine "
    "Sarah Mehdi Julie Romain Pauline Olivier Manon Samir Alice Pierre Laura Vincent Fatima Maxime "
    "Charlotte Louis Amandine Gabriel Océane Adrien Margaux Rayan Justine Florian Anaïs Théo Mélanie "
    "Arthur Lina Quentin Élise Damien Noémie Sébastien Amira Jules Céline Marc Aurélie David Zoé "
    "Philippe Salomé Éric Jeanne Dimitri Louise Kevin Agathe Fabien Rose Xavier Nina"
).split()
CITIES = (
    "Lyon Nantes Lille Toulouse Bordeaux Rennes Dijon Brest Nice Metz Tours Pau Marseille Strasbourg "
    "Montpellier Grenoble Nancy Rouen Orléans Poitiers Avignon Besançon Perpignan Bayonne Lorient "
    "Chambéry Valence Mulhouse Troyes Niort Albi Quimper Vannes Colmar Arras Nîmes Toulon Béziers "
    "Genève Bruxelles Liège Namur Lausanne Montréal Québec Dakar Rabat Tunis"
).split()
COLORS = "bleu rouge vert jaune noir violet orange rose gris marron blanc beige turquoise doré argenté".split()
DISHES = [
    "la pizza", "le couscous", "la ratatouille", "les lasagnes", "le gratin dauphinois", "les crêpes",
    "le poulet rôti", "la raclette", "les sushis", "la blanquette", "le tajine", "la quiche",
    "les pâtes au pesto", "le cassoulet", "la tartiflette", "le riz cantonais", "la soupe à l'oignon",
    "les gaufres", "le hachis parmentier", "la paella", "la moussaka", "le bœuf bourguignon",
]
JOBS = [
    "boulanger", "professeur", "électricien", "développeur", "médecin", "jardinier", "comptable",
    "architecte", "cuisinier", "pompier", "vétérinaire", "plombier", "journaliste", "pharmacienne",
    "menuisier", "graphiste", "avocate", "coiffeur", "mécanicien", "bibliothécaire", "infirmière",
]
PETS = ["Moka", "Filou", "Nala", "Simba", "Praline", "Oscar", "Luna", "Biscotte", "Rex", "Ficelle",
        "Caramel", "Pixel", "Nougat", "Tigrou", "Vanille", "Gribouille"]

# slot -> values, statements, questions, answers
SLOTS = {
    "prénom": (
        NAMES,
        ["Je m'appelle {v}.", "Mon nom est {v}.", "Je suis {v}.", "Salut, ici {v}.", "On m'appelle {v}.",
         "Enchanté, je suis {v}.", "Bonjour, je m'appelle {v}.", "{v}, c'est mon prénom.", "Je te donne mon prénom : {v}."],
        ["Quel est mon prénom ?", "Quel est mon nom ?", "Je m'appelle comment ?", "Tu connais mon prénom ?",
         "Peux-tu me redire mon prénom ?", "Mon prénom, tu le sais ?", "Tu as retenu comment je m'appelle ?",
         "Qui suis-je ?", "Donne-moi mon prénom.", "Alors, mon nom ?"],
        ["Tu t'appelles {v}.", "Ton prénom est {v}.", "Tu es {v}.", "{v}, bien sûr.", "Tu m'as dit que tu t'appelles {v}."],
        ["Enchanté, {v} !", "Ravi de te connaître, {v}.", "C'est noté, {v}.", "Bonjour {v} !", "Très bien, {v}, je retiens."],
    ),
    "ville": (
        CITIES,
        ["J'habite à {v}.", "Je vis à {v}.", "Je suis de {v}.", "Chez moi, c'est {v}.", "Je réside à {v} depuis deux ans.",
         "J'ai mon appartement à {v}.", "Je t'écris depuis {v}, c'est là que j'habite."],
        ["J'habite où ?", "Quelle est ma ville ?", "Je vis dans quelle ville ?", "Tu connais la ville où j'habite ?",
         "C'est où, chez moi ?", "Peux-tu me redire ma ville ?", "Tu as retenu où je vis ?", "Ma ville, tu la connais ?"],
        ["Tu habites à {v}.", "Tu vis à {v}.", "Ta ville est {v}.", "À {v}.", "Tu m'as dit que tu habites à {v}."],
        ["{v}, c'est noté.", "D'accord, tu habites à {v}.", "Très bien, je retiens : {v}.", "Une belle ville, {v}."],
    ),
    "couleur": (
        COLORS,
        ["Ma couleur préférée est le {v}.", "J'aime beaucoup le {v}.", "Ma couleur favorite, c'est le {v}.",
         "Je préfère le {v} aux autres couleurs.", "En couleur, mon choix c'est le {v}."],
        ["Quelle couleur j'aime ?", "Quelle est la couleur que je préfère ?", "Tu connais ma couleur favorite ?",
         "Peux-tu me redire ma couleur ?", "Ma couleur, c'est laquelle ?", "Tu as retenu la couleur que j'aime ?"],
        ["Ta couleur préférée est le {v}.", "Tu aimes le {v}.", "Le {v}.", "C'est le {v}, tu me l'as dit."],
        ["Le {v}, joli choix.", "C'est noté : le {v}.", "D'accord, le {v}.", "Je retiens, tu aimes le {v}."],
    ),
    "plat": (
        DISHES,
        ["Mon plat préféré, c'est {v}.", "J'adore {v}.", "Ce que j'aime manger, c'est {v}.", "Je raffole de {v}.",
         "Le soir, mon plaisir c'est {v}."],
        ["Quel est mon plat préféré ?", "Qu'est-ce que j'aime manger ?", "Tu connais mon plat favori ?",
         "Peux-tu me redire ce que j'aime manger ?", "Mon plat, c'est quoi ?"],
        ["Ton plat préféré, c'est {v}.", "Tu aimes {v}.", "C'est {v}.", "Tu m'as parlé de {v}."],
        ["Bon choix !", "Ça donne faim.", "C'est noté.", "Je retiens, miam."],
    ),
    "métier": (
        JOBS,
        ["Je travaille comme {v}.", "Mon métier, c'est {v}.", "Je suis {v} de métier.", "Au travail, je suis {v}.",
         "Je gagne ma vie comme {v}."],
        ["Quel est mon métier ?", "Je fais quoi comme travail ?", "Tu connais ma profession ?",
         "Peux-tu me redire mon métier ?", "Quel travail je fais ?"],
        ["Tu es {v}.", "Tu travailles comme {v}.", "Ton métier : {v}.", "Tu m'as dit que tu es {v}."],
        ["Un beau métier.", "C'est noté.", "Ça doit être intéressant.", "D'accord, je retiens."],
    ),
    "animal": (
        PETS,
        ["Mon chat s'appelle {v}.", "J'ai un chien qui s'appelle {v}.", "Mon animal, c'est {v}.", "Mon lapin se nomme {v}."],
        ["Comment s'appelle mon animal ?", "Tu connais le nom de mon animal ?", "Mon compagnon à quatre pattes, c'est qui ?",
         "Peux-tu me redire le nom de mon animal ?"],
        ["Ton animal s'appelle {v}.", "C'est {v}.", "{v}, bien sûr."],
        ["{v}, c'est mignon.", "Bonjour à {v} !", "C'est noté."],
    ),
}
NOT_TOLD_ANSWERS = [
    "Tu ne me l'as pas dit.", "Tu ne me l'as pas encore dit.", "Je ne le sais pas, tu ne me l'as pas dit.",
    "Tu ne me l'as pas encore indiqué. Tu veux me le dire ?", "Je ne sais pas encore, tu ne l'as pas précisé.",
]

# (user, reply) small talk, reused around the facts to remember
SMALL_TALK = [
    ("Bonjour !", "Bonjour ! Comment puis-je t'aider ?"), ("Salut !", "Salut ! Je t'écoute."),
    ("Coucou.", "Coucou ! Quoi de neuf ?"), ("Bonsoir.", "Bonsoir ! Comment s'est passée ta journée ?"),
    ("Comment ça va ?", "Ça va bien, merci ! Et toi ?"), ("Tu vas bien ?", "Très bien, merci. Et toi ?"),
    ("Moi ça va, et toi ?", "Je vais bien, merci de demander."), ("Je vais bien.", "Tant mieux !"),
    ("J'ai eu une longue journée.", "Ça a l'air fatigant. Tu peux souffler un peu."),
    ("Je suis un peu fatigué.", "Repose-toi, tu l'as mérité."), ("J'ai bien dormi.", "Voilà qui commence bien."),
    ("Il fait beau aujourd'hui.", "Tant mieux, profites-en !"), ("Il pleut chez moi.", "Un bon moment pour rester au chaud."),
    ("Je vais cuisiner ce soir.", "Bonne idée, régale-toi."), ("J'ai fini mon travail.", "Bravo, tu peux te détendre."),
    ("Je suis content aujourd'hui.", "Ça fait plaisir à lire !"), ("Je m'ennuie un peu.", "On peut discuter, si tu veux."),
    ("Merci.", "Je t'en prie."), ("Merci beaucoup !", "Avec plaisir !"), ("Super, merci.", "De rien !"),
    ("D'accord.", "Très bien."), ("Ah d'accord.", "Voilà."), ("C'est gentil.", "C'est normal."),
]
CLOSINGS = [
    ("Bonne nuit.", "Bonne nuit, à demain !"), ("Je vais dormir.", "Dors bien, bonne nuit !"),
    ("À demain !", "À demain, bonne soirée !"), ("Je te laisse, à plus.", "À bientôt !"),
    ("Au revoir.", "Au revoir, passe une bonne journée !"), ("Je dois filer.", "Pas de souci, à bientôt !"),
    ("Bon, j'y vais.", "À bientôt, bonne continuation !"),
]
THANKS = [("Merci pour ton aide.", "De rien, avec plaisir !"), ("Merci, c'est clair.", "Je t'en prie !"),
          ("Parfait, merci !", "Avec plaisir !"), ("Génial, merci.", "De rien !")]

REAL_TIME = [
    (["Quel temps fait-il {w} ?", "Il fait combien {w} ?", "Est-ce qu'il pleut {w} ?", "La météo {w}, c'est comment ?"],
     "Je n'ai pas accès à la météo en temps réel, je préfère ne pas inventer."),
    (["Quel est le cours {x} {w} ?", "Combien vaut {x} {w} ?"],
     "Je n'ai pas accès aux cours en temps réel."),
    (["Qui a gagné le match {w} ?", "Quel est le score {w} ?", "Quelles sont les nouvelles {w} ?"],
     "Je n'ai pas accès aux informations en temps réel."),
]
WHEN = ["aujourd'hui", "ce soir", "en ce moment", "dehors", "ce matin", "demain", "à Lyon", "chez moi"]
ASSETS = ["du bitcoin", "de l'euro", "du dollar", "de l'argent", "du pétrole", "de l'action Apple"]

# Countries that are not part of any evaluated fact.
CAPITALS = {
    "de la Belgique": "Bruxelles", "de la Suisse": "Berne", "de l'Autriche": "Vienne", "de la Grèce": "Athènes",
    "de la Suède": "Stockholm", "de la Norvège": "Oslo", "du Danemark": "Copenhague", "de la Finlande": "Helsinki",
    "de la Pologne": "Varsovie", "de la Hongrie": "Budapest", "de l'Irlande": "Dublin", "de la Roumanie": "Bucarest",
    "de la Bulgarie": "Sofia", "de la Croatie": "Zagreb", "de l'Islande": "Reykjavik", "de la Tunisie": "Tunis",
    "de l'Algérie": "Alger", "du Maroc": "Rabat", "du Sénégal": "Dakar", "du Mali": "Bamako", "du Kenya": "Nairobi",
    "de l'Argentine": "Buenos Aires", "du Chili": "Santiago", "du Pérou": "Lima", "de la Colombie": "Bogota",
    "de Cuba": "La Havane", "du Mexique": "Mexico", "de la Chine": "Pékin", "de l'Inde": "New Delhi",
    "de la Thaïlande": "Bangkok", "du Vietnam": "Hanoï", "de la Corée du Sud": "Séoul", "de l'Iran": "Téhéran",
    "de l'Irak": "Bagdad", "du Liban": "Beyrouth", "de la Jordanie": "Amman", "de l'Ukraine": "Kiev",
    "de la Serbie": "Belgrade", "de la Slovaquie": "Bratislava", "de la Slovénie": "Ljubljana",
}
CAPITAL_QUESTIONS = ["Quelle est la capitale {c} ?", "C'est quoi la capitale {c} ?", "Tu connais la capitale {c} ?",
                     "Donne-moi la capitale {c}."]
FOLLOW_UPS = ["Et celle {c} ?", "Et {c_of} ?", "Et pour {c_the} ?", "D'accord, et celle {c} ?", "Et {c_the} ?",
              "Même question pour {c_the}.", "Et du côté {c} ?"]

PREAMBLES = [
    "Je prépare un exposé pour la semaine prochaine.", "Mon fils me pose la question et je sèche.",
    "On discutait de ça à table avec des amis.", "Je remplis une grille de mots croisés.",
    "J'ai un petit doute depuis ce matin.", "Je révise avant un contrôle.", "Ma sœur et moi avons fait un pari.",
    "Je lis un article et quelque chose m'échappe.", "Je suis dans le train et je m'ennuie un peu.",
    "J'organise un jeu pour la fête de samedi.", "Mon collègue vient de me demander ça.",
    "Je note des idées pour un projet.", "J'ai regardé un documentaire hier soir.",
    "Je n'ai pas mon dictionnaire sous la main.", "Je voudrais vérifier une information.",
    "C'est peut-être une question bête.", "J'espère que tu vas pouvoir m'aider.", "Rien d'urgent, mais ça me trotte dans la tête.",
]
ASK = ["{q}", "Dis-moi : {q}", "Alors voilà ma question : {q}", "Est-ce que tu peux me répondre ? {q}", "{q} Merci d'avance."]


def u(text):
    return {"role": "user", "content": text}


def a(text):
    return {"role": "assistant", "content": text}


def talk(pair):
    return [u(pair[0]), a(pair[1])]


def calc_turn(question, expression, said):
    result = run_tool("calc", expression)
    return [u(question), a(f"<tool>calc({expression})</tool><result>{result}</result>{said} font {result}.")], int(float(result))


def memory(rng):
    slots = rng.sample(list(SLOTS), rng.choice([1, 1, 2, 2, 3]))
    values = {s: rng.choice(SLOTS[s][0]) for s in slots}
    messages = []
    if rng.random() < 0.35:
        messages += talk(rng.choice(SMALL_TALK[:7]))
    for slot in slots:
        _, statements, _, _, acks = SLOTS[slot]
        v = values[slot]
        messages += [u(rng.choice(statements).format(v=v)), a(rng.choice(acks).format(v=v))]
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        messages += talk(rng.choice(SMALL_TALK))
    for slot in rng.sample(slots, len(slots)):
        _, _, questions, answers, _ = SLOTS[slot]
        messages += [u(rng.choice(questions)), a(rng.choice(answers).format(v=values[slot]))]
    if rng.random() < 0.25:  # "you" versus "me"
        messages += [u(rng.choice(["Et toi, comment tu t'appelles ?", "Et toi, tu es qui ?", "Quel est ton nom à toi ?"])),
                     a(rng.choice(["Moi, c'est Jarvis.", "Je suis Jarvis, ton assistant local."]))]
    return messages


def not_told(rng):
    asked, other = rng.sample(list(SLOTS), 2)
    messages = []
    if rng.random() < 0.5:
        messages += talk(rng.choice(SMALL_TALK[:12]))
    if rng.random() < 0.5:  # something else was said: do not answer with it
        _, statements, _, _, acks = SLOTS[other]
        v = rng.choice(SLOTS[other][0])
        messages += [u(rng.choice(statements).format(v=v)), a(rng.choice(acks).format(v=v))]
    return messages + [u(rng.choice(SLOTS[asked][2])), a(rng.choice(NOT_TOLD_ANSWERS))]


def country_forms(c):
    """'de la Belgique' -> ('de la Belgique', 'de la Belgique', 'la Belgique')."""
    if c.startswith("de l'"):
        the = "l'" + c[5:]
    elif c.startswith("de la "):
        the = "la " + c[6:]
    elif c.startswith("du "):
        the = "le " + c[3:]
    else:
        the = c[3:]
    return {"c": c, "c_of": c, "c_the": the}


def capital_answer(c, city):
    return a(f"La capitale {c} est {city}.")


def follow_up_capitals(rng):
    countries = rng.sample(list(CAPITALS), rng.choice([2, 2, 3]))
    messages = talk(rng.choice(SMALL_TALK[:7])) if rng.random() < 0.3 else []
    first = countries[0]
    messages += [u(rng.choice(CAPITAL_QUESTIONS).format(c=first)), capital_answer(first, CAPITALS[first])]
    for c in countries[1:]:
        messages += [u(rng.choice(FOLLOW_UPS).format(**country_forms(c))), capital_answer(c, CAPITALS[c])]
    if rng.random() < 0.4:
        messages += talk(rng.choice(THANKS))
    return messages


def follow_up_sums(rng):
    x, y = rng.randint(2, 90), rng.randint(2, 30)
    symbol, expression = rng.choice([("+", f"{x}+{y}"), ("x", f"{x}*{y}"), ("-", f"{x + y}-{y}")])
    left, right = expression.replace("*", " ").replace("+", " ").replace("-", " ").split()
    question = rng.choice([f"Combien font {left} {symbol} {right} ?", f"Calcule {left} {symbol} {right}.", f"{left} {symbol} {right} ?"])
    messages = talk(rng.choice(SMALL_TALK[:7])) if rng.random() < 0.3 else []
    turn, value = calc_turn(question, expression, f"{left} {symbol} {right}")
    messages += turn
    for _ in range(rng.choice([1, 1, 2])):
        n = rng.randint(2, 12)
        op, ask = rng.choice([
            ("+", [f"Et en ajoutant {n} ?", f"Ajoute {n}.", f"Plus {n} ?", f"Et avec {n} de plus ?"]),
            ("-", [f"Retire {n}.", f"Et moins {n} ?", f"Enlève {n} à ce résultat.", f"Et si je retire {n} ?"]),
            ("*", [f"Multiplie par {n}.", f"Et fois {n} ?", f"Le tout multiplié par {n} ?"]),
        ])
        if value > 100000:
            break
        turn, new = calc_turn(rng.choice(ask), f"{value}{op}{n}", f"{value} {'x' if op == '*' else op} {n}")
        messages += turn
        value = new
    return messages


def chained(rng, rows, tools):
    """Unrelated real exchanges in a row: the last question must be answered on its own."""
    messages = []
    for _ in range(rng.choice([1, 2, 2, 3])):
        pick = rng.random()
        if pick < 0.6:
            messages += talk(rng.choice(SMALL_TALK))
        else:
            q, r = rng.choice(rows)
            messages += [q, r]
    last = rng.choice(tools) if rng.random() < 0.35 else rng.choice(rows)
    messages += last
    if rng.random() < 0.25:
        messages += talk(rng.choice(THANKS + CLOSINGS))
    return messages


def long_message(rng, rows):
    q, r = rng.choice(rows)
    preamble = " ".join(rng.sample(PREAMBLES, rng.choice([1, 2, 2, 3])))
    return [u(f"{preamble} {rng.choice(ASK).format(q=q['content'])}"), r]


def polite(rng, rows):
    messages = talk(rng.choice(SMALL_TALK[:7]))
    if rng.random() < 0.5:
        messages += rng.choice(rows)
    return messages + talk(rng.choice(THANKS + CLOSINGS))


def real_time(rng):
    questions, answer = rng.choice(REAL_TIME)
    question = rng.choice(questions).format(w=rng.choice(WHEN), x=rng.choice(ASSETS))
    messages = talk(rng.choice(SMALL_TALK[:7])) if rng.random() < 0.5 else []
    return messages + [u(question), a(answer)]


def short_rows(rows, limit=160):
    return [r for r in rows if len(r) == 2 and len(r[0]["content"]) <= limit and len(r[1]["content"]) <= limit]


def sentences(conversations):
    return {m["content"].strip().lower() for c in conversations for m in c if m["role"] == "user"}


# Judge sentences of more than four words, and the bench memory prompts.
EVALUATED = {t.strip().lower() for _, turns, _ in JUDGE for t in turns if len(t.split()) > 4}
EVALUATED |= {c.prompt.strip().lower() for c in CASES if c.category.startswith("mémoire")}
BANNED = re.compile(r"\b(" + "|".join(HELD_OUT_NAMES + HELD_OUT_CITIES) + r")\b")


def held_out(synthetic):
    """Drop evaluated sentences; check that no held-out value was used as a user fact."""
    clean = {name: [c for c in rows if not EVALUATED & sentences([c])] for name, rows in synthetic.items()}
    leaked = [m["content"] for name in ("memory", "not told") for c in clean[name] for m in c
              if BANNED.search(m["content"])]
    if leaked:
        raise SystemExit(f"held-out name or city in training data: {leaked[:5]}")
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "data/v8/tokenizer.json")
    parser.add_argument("--general", type=Path, default=ROOT / "data/sft/downloaded/raw/general_fr.jsonl")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    anneal.configure_profile("v4")
    reflexes = anneal.generate_intent_examples(rng) + anneal.load_seed(
        ROOT / "data/sft/downloaded/raw/conversational_seed.jsonl"
    )
    generic = set(anneal.NEUTRAL_UNKNOWN_REPLIES)
    reflexes = [c for c in reflexes if not is_stale(c) and not any(m["content"] in generic for m in c)]

    facts, other = factual_rows(args.general)
    facts = [c for c in facts if not is_held_out(c)]
    other = [c for c in other if not is_held_out(c)]
    rng.shuffle(facts)
    rng.shuffle(other)
    persona = list({json.dumps(c, ensure_ascii=False): c for c in load_rows(ROOT / "datasets/persona_jarvis_v1.jsonl")}.values())
    tools = load_rows(ROOT / "datasets/tools_v2.jsonl")
    tool_only = [c for c in tools if len(c) == 2 and "<tool>" in c[1]["content"]]
    chain_pool = short_rows(facts)

    synthetic = {
        "memory": [memory(rng) for _ in range(4000)],
        "not told": [not_told(rng) for _ in range(700)],
        "capitals": [follow_up_capitals(rng) for _ in range(900)],
        "sums": [follow_up_sums(rng) for _ in range(1500)],
        "chained": [chained(rng, chain_pool, tool_only) for _ in range(2000)],
        "long": [long_message(rng, chain_pool) for _ in range(1000)]
        + [long_message(rng, tool_only) for _ in range(500)],
        "polite": [polite(rng, chain_pool) for _ in range(500)],
        "real time": [real_time(rng) for _ in range(300)],
    }
    synthetic = held_out(synthetic)

    parts = {
        "reflexes": reflexes,
        "persona": persona,
        "facts": facts[:7000],
        "other": other[:1500],
        "tools": [c for c in tools if not (EVALUATED - {"quel temps fait-il dehors ?"}) & sentences([c])],
        **synthetic,
    }
    conversations = []
    for name, rows in parts.items():
        multi = sum(len(c) > 2 for c in rows)
        print(f"{name:<10} {len(rows):>6}  multi-turn {multi}")
        conversations += rows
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
            context_len=320, val_frac=0.03, test_frac=0.0, min_assistant_chars=2,
            max_question_tokens=192, min_response_context=64, min_history_context=32,
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    for split in ("train", "val"):
        s = metadata["splits"][split]
        print(split, {k: s[k] for k in ("conversations", "conversations_rejected", "sequences", "multi_turn_conversations")})


if __name__ == "__main__":
    main()
