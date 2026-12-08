# Prompt de reprise sur PC Windows

Sur le PC :

```bash
git clone https://github.com/dimitricl/LLM.git
cd LLM
git switch feat/windows-cuda
```

Puis coller dans Claude Code, ouvert à la racine du dépôt, tout ce qui suit le trait.

---

Réponds en français ; code, identifiants, commentaires et commits en anglais. Sois concis, conclusion d'abord. Ne présente jamais une hypothèse ou une estimation comme une mesure. Aucune nouvelle dépendance, aucun push et aucune modification de release sans mon accord (le dépôt est public). Sauvegarde toute config avant de la modifier.

## Contexte
TinyLLM est un LLM entraîné de zéro avec MLX sur un Mac mini M4 (16 Go). J'envisage un nouveau modèle de zéro, de même taille et même poids (86,5 M de paramètres), qui converse mieux en français. Ce PC : RTX 5060 8 Go, Ryzen 7 5700X, 32 Go de RAM, Windows. La plateforme est choisie et mesurée ; le modèle reste à décider.

Lis d'abord `docs/ctx/PROJECT_STATUS.md`, puis `docs/JARVIS_V9_V4.md` et `MODELS.md`. Le reste à la demande. Travaille sur la branche `feat/windows-cuda` (partie de `feat/native-engine`, non fusionnée dans `main`).

## Où on en est (2026-12-08)
- V9 : pré-entraînement de ~1,97 Md de tokens, val_loss 3,1587, ~4 000 tok/s sur M4 (5,7 jours).
- Jarvis 2 reste la référence. Jarvis 4 (version d'essai) suit mieux une conversation (juge 29/38 contre 8/38) mais échoue à la non-régression (14/21, seuil 17). Environ 3 900 tok/s en fine-tuning sur M4.
- Calcul avec la calculatrice : 44/100 (Jarvis 2 : 31/100). Le modèle envoie une mauvaise expression à l'outil.
- Hypothèse non testée : le tokenizer BPE découpe un nombre différemment dans la question et dans l'appel (`45` contre `4` `5)`).
- Connaissances faibles : 10 faits sur 40 donnés en conversation.
- `native/` (moteur C/NEON, ~42 Mo de mémoire) ne tourne que sur Apple Silicon. Le modèle fini reviendra sur le Mac : garder l'architecture et le format d'export, sinon adapter le moteur.

## Pistes pour un modèle de zéro (propositions, non validées)
1. Tokenizer : un chiffre = un token ; chaque balise (`<tool>`, `<result>`, rôles) = un token.
2. Corpus : moins de pages répétitives, beaucoup plus de dialogues en français, des exemples « document, question, réponse tirée du document » dès le pré-entraînement.
3. 4 à 6 Md de tokens (environ 2,6 à 3,9 jours sur le PC à 17 955 tok/s, extrapolation).
4. Fine-tuning multi-tours avec outils, et peut-être un outil de recherche locale de faits (stdlib).
5. Avant un long run : un mini-modèle de quelques millions de paramètres pour vérifier calcul et recopie.
6. Seuils fixés avant tout entraînement : calcul ≥ 90/100 (`scripts/bench_arithmetic.py`), conversation ≥ 29/38 (`scripts/eval_conversation.py`, final-turn seulement, à renforcer), non-régression ≥ 17/21.

Les deux scripts d'évaluation passent par `native/` : sur ce PC, il faudra les brancher sur un autre moteur.

## Environnement du PC (déjà installé, vérifié le 2026-12-08)
- MLX CUDA sous WSL2 (Ubuntu 26.04) : MLX 0.32.5 `cuda12`, Python 3.12, dépôt dans `~/LLM` (disque Linux, pas `/mnt/c`). Côté Windows : ni Python ni `uv`.
- `uv sync --python 3.12` (ne pas ajouter de `.python-version` : le Mac serait affecté).
- `MLX_ENABLE_TF32=0` et `MLX_USE_CUDA_GRAPHS=0` : posés par `tinyllm/__init__.py` sous Linux et par les scripts de run. Les garder : sans le premier un test de parité échoue, le second évite le bug MLX #4700 (sorties corrompues sur sm_120, ouvert le 2026-12-08).
- Essai du 2026-12-03 (`docs/PROMPT_WINDOWS_REPONSE.md`, 50 steps) : ~22 400 tok/s avec graphes, ~19 800 sans.
- Essai du 2026-12-08 (15 min, sans graphes) : 17 955 tok/s, 4,4 fois le M4 ; VRAM totale 5,0 Go sur 8 ; 63 °C au maximum ; aucune perte anormale. Débit médian 18 428 tok/s, environ 7 % sous les ~19 800 du 12-03 (sans graphes dans les deux cas) : cause de l'écart non établie.
- L'`origin` de `~/LLM` est le clone Windows (`/mnt/c/.../GitHub/LLM`), pas GitHub : un commit fait dans WSL doit être récupéré par le clone Windows avant d'être poussé.
- La section 4 du rapport du 12-03 est déjà appliquée sur cette branche, sauf `psutil` (rendu optionnel, ne pas l'ajouter) et `uv python pin`.
- Reprise depuis un checkpoint testée le 2026-12-08 (step 247 à 275, validation au step 250) : planning, curseur et optimiseur conservés.
- Bancs d'évaluation et génération longue sur CUDA : non testés.

## Données
- Le corpus tokenisé de la release `tinyllm-v9-corpus` utilise l'ancien tokenizer : bon pour mesurer la vitesse, inutilisable avec un nouveau tokenizer.
- Les textes bruts ont été supprimés : les retélécharger (sources et proportions dans `configs/pretrain_v9.json`, chargement dans `src/tinyllm/prepare.py` et `scripts/download_pretrain_v8.py`, à vérifier).
- Tokenizer et checkpoints V9 : release `tinyllm-v9-checkpoints`. Le checkpoint Jarvis 4 n'est pas publié (inutile pour un modèle de zéro).

## Suite
- Le diagnostic et la mesure de débit sont faits : le PC dépasse le seuil de 2 à 3 fois le M4. Ne pas les refaire.
- Restauration depuis les releases testée (checkpoints et corpus, SHA256 conformes ; exclure les fichiers `._*`). `pretrain_v9/best` : val_loss 3,15866.
- Un test échoue déjà : `test_train_config_has_max_hours`.
- À décider avec moi : tokenizer, corpus, essai sur mini-modèle (pistes ci-dessus), moteur pour les évaluations.

Aucun entraînement de plus d'une heure sans mon accord, toujours avec reprise par checkpoint, et mise en veille désactivée pour les longs runs.

## Fin de session : retour vers le Mac
Le Mac ne saura que ce qui est dans le dépôt. Avant de terminer :
1. Mets à jour `docs/ctx` (faits vérifiés : ce qui a été fait, mesures, décisions, suite prévue).
2. Commite sur ta branche, puis demande-moi l'accord pour la pousser.
3. Donne-moi le nom de la branche. Les fichiers lourds (poids, checkpoints, corpus) ne vont pas dans git : dis-moi où ils sont et lesquels rapporter sur le Mac.
