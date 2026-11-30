# Agent `evaluation_v2` — harness legacy + checkpoints v2

Statut : **terminé et testé** dans `/tmp/opencode/lp_agents/evaluation_v2`.
Périmètre respecté : seuls `scripts/evaluate_selected.py`, `scripts/eval_report.py`
et le nouveau `tests/test_eval_v2.py` sont modifiés. Aucun changement dans
`env.py`, `model.py`, `ppo.py`, `runs/`, `models/` ou `vendor/`.

## 1. Objectif

Le harness d'évaluation walk-forward chargeait les checkpoints avec
`scripts/evaluate.py::load_model`, qui construit toujours un modèle à
`N_FEATURES = 35` et aux têtes legacy `(3, 5, 5, 3)`. Un checkpoint
`features_v2` (81/84 features) ou `widths_v2` (tête largeur à 8) ne pouvait donc
pas être évalué, et un chargement forcé aurait produit soit une erreur de
shape, soit une évaluation silencieusement fausse.

Le harness :

- lit `checkpoint["env"]`, `checkpoint["n_features"]`,
  `checkpoint["action_head_sizes"]` et les flags racine ;
- retombe sur les tenseurs (`in_proj`, `heads.N`) et sur les défauts legacy
  quand ces métadonnées sont absentes ;
- construit `EnvConfig` avec `features_v2`, `widths_v2`, `execution_model` et
  propage cette config à chaque fold ;
- valide `n_features == feature_dim(EnvConfig)` et
  `action_head_sizes == action_head_sizes(EnvConfig)` **avant** de charger les
  poids ;
- écrit la config et les dimensions du checkpoint dans le JSON et le Markdown.

## 2. Fichiers

| Fichier | Modification |
|---|---|
| `scripts/evaluate_selected.py` | `CheckpointError`, `CheckpointInfo`, `load_checkpoint`, propagation `EnvConfig`, validation des dimensions, baselines sur la table de largeurs active, option `--check-config`, métadonnées de rapport |
| `scripts/eval_report.py` | section « Configuration du checkpoint », ligne de config dans l'en-tête, colonnes config dans la comparaison et le CSV, colonne « Bins eff. méd. » |
| `tests/test_eval_v2.py` | 16 tests : legacy, v2 81/84, erreurs de dimensions, propagation aux folds, baselines v2, rapport, smoke CLI |

Aucun fichier coeur n'est modifié. `scripts/evaluate.py` reste legacy pour les
autres scripts (`benchmark_top_tokens.py`, `live_paper.py`, etc.) : seul
`evaluate_selected.py` sait charger les checkpoints v2. L'ancien nom
`evaluate_selected.load_model` est conservé comme alias de `load_checkpoint`
(modèle + config) pour les appelants externes.

## 3. Comportement du loader

### 3.1 Résolution des flags

Pour `features_v2`, `widths_v2`, `execution_model` :

1. valeur racine du checkpoint si présente
   (`ckpt["features_v2"]`, etc.) ;
2. sinon valeur dans `ckpt["env"]` ;
3. sinon `False` (comportement legacy).

Un désaccord racine/env est conservé dans `CheckpointInfo.warnings` et affiché
dans le rapport ; la valeur racine est prioritaire. Les champs futurs inconnus
de `EnvConfig` sont ignorés mais listés dans `unknown_env_fields` (la validation
des dimensions reste le filet de sécurité).

### 3.2 Résolution des dimensions

| Information | Source 1 | Source 2 (legacy) |
|---|---|---|
| `n_features` | `ckpt["n_features"]` | `ckpt["model"]["in_proj.weight"].shape[1]` |
| `action_head_sizes` | `ckpt["action_head_sizes"]` | `heads.N.weight.shape[0]`, triés par `N` |
| `d_model` / `n_layers` / `n_heads` | `ckpt["train"]` | obligatoires |
| `ff_dim` | `ckpt["train"]["ff_dim"]` | défaut 512 |

Si les deux sources existent, elles doivent concorder ; sinon
`CheckpointError` explicite (métadonnées menteuses ou checkpoint corrompu).

### 3.3 Validation

Après construction de `EnvConfig` :

```text
n_features          == feature_dim(EnvConfig)
action_head_sizes   == action_head_sizes(EnvConfig)
pos.shape[1]        == env.decisions + 1
```

La longueur des embeddings de position est aussi contrôlée : un checkpoint
sauvegardé avec une autre valeur de `decisions` produit une erreur explicite au
lieu d'un échec `load_state_dict` générique.

Exemple de message (testé) quand un modèle 84 est chargé avec les flags legacy :

```text
checkpoint incompatible: .../broken_flags.pt: dimension d'entree incoherente —
le checkpoint attend n_features=84 (source: metadata), mais
EnvConfig(features_v2=False, widths_v2=False, execution_model=False) demande
35 colonnes. Verifier les flags features_v2/widths_v2 ou le checkpoint.
```

Le code retour est `2`, avant toute évaluation. Un désaccord de têtes produit
le même type de message (`tetes d'action incoherentes`, valeurs attendues et
observées).

### 3.4 Propagation aux folds

`EvalOptions` porte désormais `env_template: EnvConfig | None`. Pour chaque
fold, `build_env_bundle` part de cette config et ne remplace que les champs
liés au dataset et au fold :

```text
decisions, minutes_per_decision, ctx, market_path, pool_params_override,
tvl_sol_fixed, turnover_fixed, capital_sol_fixed, p0_sol_fixed,
retail_rate_fixed, priority_micro_fixed, existing_bin_arrays, real_bins,
synthetic_bg, observed_fee_rate, observed_volume_sol, observed_swaps,
gas_sol, token_decimals, mirror=False
```

Conséquence : un checkpoint v2 évalue exactement le même layout que celui avec
lequel il a été entraîné (features, largeurs, exécution, reward/gate), sans
réintroduire les chemins de marché du dataset d'entraînement.

### 3.5 Baselines et largeurs v2

`baselines.py` utilise les constantes legacy (`WIDTH_PCTS` à 5 entrées).
`evaluate_selected.py` ne le modifie pas ; il utilise désormais la table active
de l'environnement (`env.width_pcts`, `env.action_head_sizes`) pour :

- `fixed_range_20pct` : index 6 en v2 (20 %), index 3 en legacy ;
- `periodic_1h` : largeur cible convertie dans la table active ;
- `random` : tirage uniforme sur les 8 largeurs en v2 (au lieu de 5) ;
- `affordable_width_index` : repli sur la largeur réalisable dans la table
  active, pas dans la table legacy.

L'épisode expose aussi `effective_width_bins` (nombre de bins réellement
utilisés) en plus de `effective_width_pct`.

## 4. Rapport

Le JSON contient `meta.checkpoint_config` :

```json
{
  "layout": "features_v2+widths_v2+execution_model",
  "n_features": 84,
  "feature_dim": 84,
  "dimensions_match": true,
  "action_head_sizes": [3, 8, 5, 3],
  "width_pcts": [null, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35],
  "features_v2": true,
  "widths_v2": true,
  "execution_model": true,
  "n_features_source": "metadata",
  "head_sizes_source": "metadata",
  "flag_sources": {"features_v2": "checkpoint", "widths_v2": "checkpoint", "execution_model": "checkpoint"},
  "decisions": 288,
  "ctx": 64,
  "reward_mode": "hedged",
  "execution_failure_probability": 0.02,
  "d_model": 32,
  "n_layers": 1,
  "n_heads": 2,
  "ff_dim": 64
}
```

Le Markdown ajoute :

- une ligne `Configuration` dans l'en-tête (layout, features, têtes) ;
- une section `## Configuration du checkpoint` avec un tableau
  fichier/SHA/layout/features/têtes/flags/largeurs/modèle et la ligne
  « Cohérence des dimensions : **oui** » ;
- une colonne « Bins eff. méd. » dans les métriques de risque ;
- `render_comparison` affiche `Config`, `Entrée` et `Têtes` par checkpoint ;
- le CSV ajoute `effective_width_bins_median`, `checkpoint_layout`,
  `checkpoint_n_features`, `checkpoint_action_head_sizes`, `features_v2`,
  `widths_v2`, `execution_model`.

Un ancien JSON sans `meta.checkpoint_config` reste rendu : la section indique
que le rapport est antérieur à l'intégration v2.

## 5. Commandes

Toutes les commandes sont à lancer depuis la copie de l'agent
(`/tmp/opencode/lp_agents/evaluation_v2`).

### 5.1 Legacy

```bash
# Vérifier un checkpoint avant une longue évaluation
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt --check-config

# Smoke : 1 token, 1 seed, folds journaliers
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt \
  --limit 1 --seeds 1 --segment-days 1 \
  --out runs_agent/smoke_legacy.json --markdown runs_agent/smoke_legacy.md
```

Sortie `--check-config` constatée :

```text
layout          : legacy
n_features      : 35 (attendu 35, source state_dict)
tetes d'action  : (3, 5, 5, 3) (source state_dict)
features_v2     : False (source legacy)
widths_v2       : False (source legacy)
execution_model : False (source legacy)
```

### 5.2 v2

```bash
# Un checkpoint v2 (produit par train_general.py avec les flags)
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint runs_agent/lp_v6_full_v2/latest.pt \
  --check-config

# Smoke v2 : 1 token, 1 seed, folds journaliers
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint runs_agent/lp_v6_full_v2/latest.pt \
  --limit 1 --seeds 1 --segment-days 1 \
  --out runs_agent/smoke_v2.json --markdown runs_agent/smoke_v2.md

# Évaluation complète
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint runs_agent/lp_v6_full_v2/latest.pt \
  --seeds 3 --segment-days 5 \
  --out runs_agent/eval_full_v2.json --markdown runs_agent/eval_full_v2.md
```

Les flags d'évaluation restent ceux du checkpoint. Pour une sensibilité
d'exécution, le mode d'exécution étant dans la config du checkpoint, il n'y a
pas encore d'override CLI dédié : entraîner un checkpoint avec les paramètres
voulus ou modifier la config avant évaluation. Le reste (`--fee-mode`,
`--capital-sol`, `--gas-sol`, `--no-recenter-bins`, `--synthetic-bg`) continue
de s'appliquer par-dessus.

### 5.3 Rapport et comparaison

```bash
# Rapport depuis un JSON
/home/legrandmonarqque/mg2/bin/python scripts/eval_report.py \
  runs_agent/eval_full_v2.json \
  --out runs_agent/eval_full_v2.md --csv runs_agent/eval_full_v2.csv

# Comparer legacy et v2 (la config et les dimensions apparaissent)
/home/legrandmonarqque/mg2/bin/python scripts/eval_report.py \
  runs_agent/smoke_legacy.json runs_agent/smoke_v2.json \
  --out runs_agent/compare_legacy_v2.md
```

## 6. Exemples de checkpoints

| Checkpoint | Layout | `n_features` | Têtes | Largeurs | Source |
|---|---|---:|---|---|---|
| `models/grand_generaliste.pt` | legacy | 35 | `(3, 5, 5, 3)` | 2–35 % (5) | tenseurs, aucune métadonnée v2 |
| `models/petit_base.pt` | legacy | 35 | `(3, 5, 5, 3)` | 2–35 % (5) | tenseurs |
| checkpoints d'entraînement v2, `features_v2=True` seul | `features_v2` | 81 | `(3, 5, 5, 3)` | 2–35 % (5) | `env` + métadonnées |
| checkpoints d'entraînement v2, `features_v2=True, widths_v2=True` | `features_v2+widths_v2` | 84 | `(3, 8, 5, 3)` | 1 bin, 0.5–35 % (8) | `env` + métadonnées |
| `runs_agent/fake_v2_84.pt` (test) | `features_v2+widths_v2+execution_model` | 84 | `(3, 8, 5, 3)` | 1 bin, 0.5–35 % (8) | checkpoint factice, poids aléatoires |

Les deux layouts v2 réellement produits par le coeur sont 81 et 84. Les têtes
81 restent `(3, 5, 5, 3)` ; seules les têtes 84 (ou `widths_v2` seul, 38
features) passent la largeur à 8.

## 7. Tests

```text
$ /home/legrandmonarqque/mg2/bin/python -m pytest tests/test_eval_v2.py -q
16 passed in 7.87s

$ /home/legrandmonarqque/mg2/bin/python -m pytest tests/test_eval_selected.py -q
17 passed

$ /home/legrandmonarqque/mg2/bin/python -m pytest -q
447 passed, 3 skipped, 420 subtests passed in 31.52s
```

Couverture de `tests/test_eval_v2.py` :

1. checkpoint legacy sans métadonnées : 35 features, têtes 3/5/5/3, sources
   `state_dict`, forward et `LPEnv` en 35 ;
2. checkpoint v2 81 features, têtes 3/5/5/3 ;
3. checkpoint v2 84 features, têtes 3/8/5/3, largeurs 1 bin/0.5–35 % ;
4. checkpoint v2 sans métadonnées racine : flags lus dans `env`, tuples/listes
   coercés ;
5. conflit flag racine/env signalé, valeur racine prioritaire ;
6. propagation des flags au `EnvConfig` d'un fold (`n_features=84`, reset 84) ;
7. baselines sur la table active (20 % → index 6 en v2, 3 en legacy ; random
   sur 8 largeurs) ;
8. épisode modèle v2 bout-en-bout (84 features, 2 seeds, tête largeur 8) ;
9. erreur explicite de dimension (checkpoint 84 avec flags legacy) ;
10. erreur explicite de tête (métadonnées 3/5/5/3 contre tenseurs 3/8/5/3) ;
11. erreur explicite métadonnées/state_dict (`n_features` menteur) ;
12. erreur explicite de longueur des embeddings de position (`decisions`) ;
13. rapport : section config, comparaison, CSV ;
14. rétro-compatibilité d'un ancien JSON sans config ;
15. `--check-config` sans dataset ;
16. smoke CLI `--limit 1` sur `models/grand_generaliste.pt` (checkpoint réel,
    dataset réel) → 4 épisodes, `n_errors=0`, config legacy 35/(3,5,5,3).

### Régression legacy

Un run `--limit 1 --seeds 1 --segment-days 1` avec
`transformer,no_trade,fixed_range_20pct` a été exécuté avant/après sur
`models/grand_generaliste.pt` (CPU, mêmes seeds). Les métriques par épisode
(`final_pnl_pct`, `excess_vs_hodl_pct`, `fees_pct`, `costs_pct`, `il_pct`,
`repositions`, `max_drawdown_pct`) sont **identiques à 1e-12**. Seul le nouveau
champ `effective_width_bins` apparaît. Artefacts :
`runs_agent/baseline_before.json` et `runs_agent/baseline_after.json`.

### Smoke v2 factice

`runs_agent/fake_v2_84.pt` (poids aléatoires) évalué avec
`--limit 1 --seeds 1 --segment-days 1 --policies transformer,fixed_range_20pct,random` :

```text
checkpoint      : .../fake_v2_84.pt
layout          : features_v2+widths_v2+execution_model
n_features      : 84 (attendu 84, source metadata)
tetes d'action  : (3, 8, 5, 3) (source metadata)
largeurs        : 1 bin, 0.5 %, 1 %, 2 %, 5 %, 10 %, 20 %, 35 %
```

12 épisodes, `n_errors=0`, rapport `runs_agent/smoke_v2_84.md`. Les PnL ne
signifient rien (poids aléatoires) ; le run valide uniquement le chemin
d'inférence, la table de largeurs et les baselines.

## 8. Limites

1. **Pas de rechargement du modèle par les autres scripts** : `evaluate.py`,
   `benchmark_top_tokens.py`, `live_paper.py`, etc. utilisent encore
   `N_FEATURES=35`. Seul `evaluate_selected.py` est v2-aware. Le coordinateur
   peut réutiliser `load_checkpoint` dans ces scripts dans une passe ultérieure.
2. **Checkpoints factices** : les tests 81/84 utilisent de petits modèles à
   poids aléatoires. Ils valident le layout, pas la qualité d'une politique.
3. **Espace d'action v2 partiel** : l'environnement coeur garde 4 têtes, une
   seule position et les actions `keep/reposition/withdraw`. Le multi-position,
   le retrait partiel et les 7 têtes factorisées d'`actions_v2.py` ne sont pas
   évalués ici.
4. **Flags d'exécution non overridables en CLI** : ils viennent du checkpoint.
   Pour tester `execution_failure_probability` ou le slippage, il faut
   entraîner un checkpoint avec ces valeurs (ou éditer la config en Python).
5. **`unknown_env_fields`** : un champ futur inconnu est ignoré. Si ce champ
   change le layout (nouvelles features, nouvelle tête), la validation
   `n_features`/`action_head_sizes` échoue, mais un changement de sémantique à
   dimension constante ne serait pas détecté.
6. **Le loader suppose l'ordre des têtes `heads.0..N`** (comme `model.py`).
   Un state_dict avec des têtes permutées serait chargé sans erreur mais
   produirait des actions incohérentes ; ce cas n'existe pas dans le code
   actuel.
7. **Les limites du harness d'évaluation restent celles du rapport
   `evaluation.md`** : snapshot de liquidité statique, frais en champ moyen
   (ou exécution simplifiée), folds indépendants, biais post-ATH, largeur
   plafonnée à 70 bins.
8. **La grande évaluation 34 tokens × 3 seeds n'a pas été relancée** : les
   tests couvrent 1 token. Le runtime reste dominé par l'inférence ; le smoke
   1 token/4 folds prend ~2 s sur GPU.
9. **Confiance des checkpoints** : le loader utilise `torch.load(..., weights_only=False)`
   car le fichier contient la config `env` et les métadonnées. Ne charger que
   des checkpoints produits par le projet (pas de fichier externe non fiable).

## 9. Intégration

Pour le coordinateur :

1. copier `scripts/evaluate_selected.py` et `scripts/eval_report.py` dans le
   tronc ;
2. copier `tests/test_eval_v2.py` ;
3. ne rien changer dans `env.py` / `model.py` : le loader s'appuie uniquement
   sur `feature_dim`, `action_head_sizes`, `width_pcts`, `EnvConfig` et
   `LPTransformer(head_sizes=...)` déjà exposés par `integration_core` ;
4. vérifier après fusion :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/evaluate_selected.py \
  --checkpoint models/grand_generaliste.pt --check-config
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_eval_v2.py tests/test_eval_selected.py -q
```

La rétro-compatibilité est assurée par le chemin legacy (métadonnées absentes →
inférence depuis les tenseurs, flags `False`) et par le test de régression
bit-à-bit sur `models/grand_generaliste.pt`.
