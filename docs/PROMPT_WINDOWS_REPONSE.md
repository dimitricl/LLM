# Réponse à PROMPT_WINDOWS.md (essai du 2026-12-03)

Machine : RTX 5060 8 Go (sm_120, pilote 621.47), Ryzen 7 5700X, 32 Go, Windows 11,
WSL 3.0.5 avec Ubuntu 26.04. L'environnement d'essai a ensuite été supprimé : seul ce
rapport est conservé.

## 1. Vérifié

### Faisabilité
MLX 0.32.5 (`mlx[cuda12]`, Python 3.12) fonctionne sous WSL2. Le code ne tourne pas tel quel :
il faut le correctif et les dépendances de la section 4.

### Mesures (50 steps, `configs/pretrain_v9.json`, TF32 désactivé, `mx.random.seed(42)`)
| | Graphes CUDA activés | Désactivés |
|---|---|---|
| Débit cumulé | ~22 400 tok/s | ~19 800 tok/s |
| Pic mémoire MLX | 3,5 Go | 3,2 à 3,4 Go |
| Loss au step 50 | 8,5654 | 8,5651 |

- Référence M4 : ~4 019 tok/s.
- Premier essai (TF32 activé, graine non fixée) : pic `nvidia-smi` de 5,4 Go avec graphes,
  dont ~0,8 Go pris par Windows ; ~79 % d'utilisation, 58 °C au maximum.

### Restauration depuis les releases
- SHA256 du corpus : OK. Aucun SHA256 n'est fourni pour les checkpoints.
- `pretrain_v9/best` : val_loss 3,15865 (enregistrée : 3,15867), avec et sans graphes (TF32 activé).
- Les archives contiennent des fichiers `._*` de macOS.

### Tests, build, lint
- Avec `MLX_ENABLE_TF32=0` : 240 réussis, 1 échec connu (`test_train_config_has_max_hours`).
- Sans ce réglage, `test_kv_cache_matches_full_forward` échoue aussi : MLX active TF32 par
  défaut (écart GPU/CPU ~1,5e-3 sur `matmul`, ~2e-6 sans TF32).
- Build OK. Ruff : 208 erreurs, autant sans les changements.

### Problèmes rencontrés
- `train.py` lit `memory_size`, MLX CUDA expose `total_memory`.
- `psutil` est importé (`sft_train.py`, `distill.py`) mais non déclaré.
- En-têtes CUDA absents sans `nvidia-cuda-runtime-cu12`.
- `nvidia-cudnn-cu12` 9.29.0.40 : wheel Windows seul sur PyPI, à limiter à `<9.29`.

## 2. Hypothèses et estimations (non vérifiées)
- Pré-entraînement V9 complet : ~24 h avec graphes, ~28 h sans (extrapolé de 50 steps).
- Le bug MLX [#4700](https://github.com/ml-explore/mlx/issues/4700) (sorties corrompues sur
  Blackwell, ouvert) ne s'est pas manifesté ; il est intermittent et la génération sur longue
  durée n'a pas été testée.
- La piste la plus prometteuse pour converser en français est un LoRA sur un petit modèle
  pré-entraîné, avec de bonnes données multi-tours. Le Mac mini peut suffire pour cela.
- PyTorch conviendrait mieux à la piste LoRA (outils plus répandus). Aucun essai PyTorch fait.
- Optimiser le code sur le Mac ne donnerait probablement pas un facteur 5 (boucle non profilée).
- De meilleures données peuvent améliorer réflexes et reformulations, pas donner des
  connaissances fiables à 86 M de paramètres.

## 3. Prochaines étapes proposées
1. Test de conversation multi-tours avec des formulations absentes de l'entraînement.
2. Données de dialogue en français variées, avec contrôle des rejets au filtrage.
3. Comparer modèle maison et LoRA à partir de débits mesurés, licences vérifiées.

## 4. Pour refaire l'installation
Cloner dans le disque Linux (pas `/mnt/c`), `uv python pin 3.12`, appliquer les changements
ci-dessous, puis `uv lock && uv sync`. Utiliser `MLX_ENABLE_TF32=0`, et
`MLX_USE_CUDA_GRAPHS=0` par prudence pour la génération et les bancs.

`pyproject.toml`, dans `dependencies`, remplacer `"mlx>=0.22",` par :

```toml
    "mlx>=0.22; sys_platform != 'linux'",
    "mlx[cuda12]>=0.32.5; sys_platform == 'linux'",
    "nvidia-cuda-runtime-cu12==12.9.*; sys_platform == 'linux'",
    "psutil>=5.9",
```

et ajouter :

```toml
[tool.uv]
# nvidia-cudnn-cu12 9.29.0.40 ships a Windows wheel only.
constraint-dependencies = ["nvidia-cudnn-cu12<9.29"]
```

`src/tinyllm/train.py` :

```python
def _memory_size(info: dict) -> int:
    # Metal reports "memory_size", the CUDA backend reports "total_memory".
    return info["memory_size"] if "memory_size" in info else info["total_memory"]
```

et dans `train()`, remplacer les deux lignes lisant `info["memory_size"]` par
`memory_size = _memory_size(_device_info())`.
