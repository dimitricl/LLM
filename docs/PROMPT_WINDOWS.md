# Prompt de reprise sur PC Windows

À coller dans Claude Code, ouvert à la racine du dépôt cloné.

---

Réponds en français ; code, commentaires et commits en anglais. Sois concis. Ne présente jamais une hypothèse comme un fait.

## Contexte
Ce dépôt contient TinyLLM, un LLM entraîné de zéro avec MLX sur un Mac M4 (projet clos le 2026-11-18). Je repars sur une base propre sur ce PC : RTX 5060 8 Go, Ryzen 7 5700X, 32 Go de RAM, Windows. But : un petit modèle qui converse correctement en français.

Lis d'abord `docs/ctx/PROJECT_STATUS.md`, `MODELS.md` et `docs/V9_RESULTS.md`. Le reste à la demande.

## Constats sur la version précédente
- V9 : 86,5 M de paramètres, ~1,97 Md de tokens, val_loss 3,1587, ~4 000 tok/s sur M4 (5,7 jours).
- Banc neutre de 45 cas : `anneal_a` 12, Jarvis v2 avec outils 20, LFM2.5-350M 39, LFM3-1.7B 42.
- `anneal_a` faisait 21/21 au test de régression (mots-clés, cas familiers) mais 12/45 au banc neutre.
- Données professeur (Qwen2.5-1.5B) : 39 acceptées sur 9 893 (doublons 4 871, sans ponctuation finale 2 703, trop longues 2 087). Hypothèse non vérifiée : réponses coupées à la génération.
- SFT v8 : ~13 % de conversations à plusieurs tours dans le train.
- L'annealing reposait sur peu de séquences et des réponses issues de listes fixes : le modèle ne généralise pas aux reformulations.

## Phase 1 : diagnostic (ne rien installer ni modifier sans mon accord)
1. Vérifie GPU, pilote NVIDIA, CUDA, Python, `uv`, WSL2, espace disque.
2. Détermine ce qui fonctionne ici. Compare :
   - WSL2 + `mlx[cuda12]` (le code reste tel quel ; compatibilité RTX 5060 à vérifier) ;
   - portage en PyTorch (Windows natif ou WSL2).
   Consulte la documentation actuelle plutôt que ta mémoire.
3. Rends un tableau (faisabilité, travail, risques) et une recommandation. Puis attends ma décision.

## Phase 2 : mise en route
- Propose la configuration, puis applique-la après accord. Sauvegarde toute config avant de la modifier.
- Lance les tests. Un échec est déjà connu : `test_train_config_has_max_hours`.
- Fais un essai de 20 à 50 steps avec `configs/pretrain_v9.json` (sortie dans un nouveau dossier) et mesure tok/s et VRAM. Corpus tokenisé : release GitHub `tinyllm-v9-corpus` (voir `MODELS.md`, vérifie les SHA256). La restauration depuis les releases n'a jamais été testée.

## Phase 3 : plan, avant tout entraînement long
1. Un test de conversation multi-tours avec des formulations absentes de l'entraînement (rappel du prénom, relances, accusés de réception, refus). Il sert de juge.
2. Des données de dialogue en français, variées et multi-tours ; contrôle des rejets au filtrage avant d'entraîner.
3. Compare honnêtement : modèle maison (de zéro ou depuis les checkpoints publiés) contre LoRA sur un petit modèle pré-entraîné, avec durée estimée à partir du débit mesuré. Vérifie les licences.

Aucun entraînement de plus d'une heure sans mon accord, et toujours avec reprise possible par checkpoint.
