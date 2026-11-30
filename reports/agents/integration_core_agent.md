# Rapport agent `integration_core`

Date : 2026-11-19
Workspace : `/tmp/opencode/lp_agents/integration_core`
Python : `/home/legrandmonarqque/mg2/bin/python`

Sources lues : `AGENT_PLAN.md` et les `AGENT_REPORT.md` des agents
`features`, `actions`, `execution` et `reward`. Le fichier
`reports/AGENT_STATUS.md` n'existe pas dans ce workspace ; les rapports
individuels ont servi de reference.

## 1. Resume

Les modules `features_v2.py`, `actions_v2.py` et `execution.py` sont maintenant
branches dans le coeur de l'entrainement derriere trois flags desactives par
defaut :

- `EnvConfig.features_v2` : ajoute 46 features a l'observation ;
- `EnvConfig.widths_v2` : 8 largeurs, dont 1 bin et 0.5 % ;
- `EnvConfig.execution_model` : priority fee, slippage, echecs, claim/compound.

Le comportement par defaut est identique a l'ancien code (digest SHA-256 d'un
rollout bit a bit egal). Les anciens checkpoints restent chargeables.

Tests : **26 nouveaux tests**, suite complete **431 passed, 3 skipped,
420 subtests passed**.

## 2. Fichiers

| Fichier | Nature |
|---|---|
| `meteora_lp/env.py` | modifie : `EnvConfig`, layout, features v2, largeurs v2, execution |
| `meteora_lp/hard_env.py` | modifie : claim des frais externes en mode execution |
| `meteora_lp/vec_env.py` | modifie : dimension lue depuis `env.n_features` |
| `meteora_lp/ppo.py` | modifie : dimension et tetes dynamiques, metadonnees checkpoint |
| `meteora_lp/model.py` | modifie : `head_sizes` optionnel (defaut legacy) |
| `scripts/train_general.py` | modifie : flags CLI, config/checkpoint |
| `tests/test_integration_core.py` | nouveau : 26 tests |
| `INTEGRATION.md` | nouveau : guide d'integration, shapes, risques, phase 2 |
| `AGENT_REPORT.md` | ce rapport |
| `runs_agent/cli_smoke_dataset.json` | dataset minimal pour le smoke CLI |
| `runs_agent/cli_smoke/` | sortie du smoke CLI (flags v2 + execution) |
| `runs_agent/cli_default_smoke/` | sortie du smoke CLI par defaut |

Aucun dataset, checkpoint, fichier de `runs/`, `models/`, `vendor/` ou training
en cours n'a ete modifie.

Dependance : `env.py` importe `features_v2.py`, `actions_v2.py` et
`execution.py`. Le merge doit inclure ces modules (deja presents dans les
copies agents) avant de tester le coeur.

## 3. Design et compatibilite

### 3.1 Constantes legacy conservees

`WIDTH_PCTS`, `ACTION_HEAD_SIZES` et `N_FEATURES` restent les constantes
historiques (`(2,5,10,20,35) %`, `(3,5,5,3)`, `35`). Les largeurs v2 vivent dans
`WIDTH_PCTS_V2`, `ACTION_HEAD_SIZES_V2` et les helpers :

```python
action_head_sizes(cfg)  # (3,5,5,3) ou (3,8,5,3)
width_pcts(cfg)         # WIDTH_PCTS ou WIDTH_PCTS_V2
feature_dim(cfg)        # 35, 38, 81 ou 84
feature_names_for(cfg)  # noms des colonnes de window()
```

Ce choix evite de casser `baselines.py`, `simulate_fixed_range.py`,
`evaluate_selected.py`, `live_paper.py`, `predictive.py` et les checkpoints
existants, qui importent les constantes legacy.

### 3.2 Dimension d'entree

| Config | `n_features` |
|---|---:|
| defaut | **35** (19 + 16) |
| `features_v2` | **81** (19 + 46 + 16) |
| `widths_v2` | **38** (19 + 19) |
| les deux | **84** (19 + 46 + 19) |

`LPEnv` et `HardTokenEnv` exposent `n_features`, `feature_names`,
`action_head_sizes`, `width_pcts`. `vec_env` lit `env.n_features` et
`env.action_head_sizes`; `ppo` lit `feature_dim(env_cfg)` et
`action_head_sizes(env_cfg)`; `model.LPTransformer` accepte `head_sizes`.

### 3.3 Checkpoints

| Cas | Statut |
|---|---|
| Ancien checkpoint (config sans nouveaux champs) | charge, modele 35 |
| Ancien checkpoint + `init_checkpoint` | charge, memes shapes |
| Checkpoint `features_v2` / `widths_v2` | doit etre recharge avec les memes flags |
| Ancien modele avec `features_v2=True` | incompatible (`in_proj` / one-hot) |

Le checkpoint sauvegarde `n_features`, `action_head_sizes`, `features_v2`,
`widths_v2`, `execution_model` et la config `env` complete. Un test verifie le
`load_state_dict` d'un modele historique et le round-trip `EnvConfig(**asdict)`.

## 4. Features v2

- `window()` retourne `(ctx, n_features)` ;
- une ligne : `19 features v1 + 46 features v2 (si actif) + one-hot action` ;
- `env.feature_names` couvre toutes les colonnes, y compris les one-hot ;
- `FeatureExtractorV2` est instancie par episode dans `reset()`, avec
  `bar=5 min` et `capital_sol` de l'env ;
- les unites sont converties de brut vers humain/SOL dans
  `_features_v2_block` ;
- normalisation par defaut (`normalize_features(stats=None)`, clip +/-5) ;
  aucune statistique ajustee sur les donnees dans cette passe ;
- les bins sont limites a `active +/- 128` : `liq_near_frac` reste exact,
  `liq_hhi` / `liq_total_value_log` deviennent locaux au-dela ;
- la position est passee via `PositionState` (wallet, position, frais pendants
  et reclames, equity, PnL vs HODL, age, cout d'entree).

Mesure de cout : ~0.15 ms par decision avec 81 bins, soit ~5-10 s par iteration
pour 128 envs x 288 decisions. Nul si `features_v2=False`.

## 5. Largeurs v2

Sur GTA6 (`bin_step=20`, `active_id=-4537`) :

```text
legacy : [10, 25, 48, 70, 70]      (2,5,10,20,35 %)
v2     : [ 1,  3,  5, 10, 25, 48, 70, 70]
         1bin 0.5 1%  2%  5% 10% 20% 35%
```

`_width_bins` retourne 1 pour l'index 0, puis
`ceil(log1p(pct) / log1p(bin_step/1e4))`, plafonne a 70. Le mode legacy garde
son minimum historique de 2 bins. Le one-hot et la tete de largeur passent de 5
a 8 entrees. `_range_bounds` est inchange ; pour 1 bin centre, il donne
`[active, active]`.

Le multi-position et le retrait partiel de `actions_v2.py` ne sont pas integres
dans cette passe (une seule position, 4 tetes, `keep/reposition/withdraw`).

## 6. Execution

Mode active par `execution_model=True`.

- open : `simulate_open` (tx + loyer position + BinArray + slippage) ;
- reposition : `simulate_reposition` (bundle close+open ; le claim est dans le
  close et le depot suivant le rede pose : claim-compound) ;
- withdraw : `simulate_withdraw` (close + claim) ;
- frais externes `HardTokenEnv` : `simulate_claim` a chaque bougie.

Comptabilite :

```text
succes : gas -= cash_cost_lamports + slippage_lamports
         rent_locked += rent_paid - rent_refunded - sunken_rent
echec  : etat inchange ; gas -= cost_lamports si charge_fee_on_failure
```

Les couts passent par `gas`, donc le suivi `_fees_flow` / `_costs_flow` et les
recompenses `hedged` / `pnl` / `breakeven` les incluent sans double comptage.
Le RNG d'execution est separe (`seed + 1_000_003`), donc la trajectoire de
marche ne change pas quand on active l'execution.

Defauts : `execution_failure_probability=0.0`, `execution_slippage_bps=10`,
`execution_retry_attempts=2`, `execution_charge_fee_on_failure=True`.
Le taux d'echec est volontairement nul pour un entrainement stable ; l'activer
via `--execution-failure-probability 0.02` pour une evaluation realiste.

`info` expose `exec_*` (action, succes, cout, frais tx, slippage, loyer perdu,
tentatives, latence, erreur) et `claim_exec_*` pour les frais externes.

## 7. CLI

Nouveaux flags de `scripts/train_general.py` :

```text
--features-v2
--widths-v2
--execution-model
--execution-failure-probability FLOAT   (defaut 0.0)
--execution-slippage-bps FLOAT          (defaut 10.0)
```

Exemples :

```bash
# Baseline inchangee
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
  --dataset runs/general_dataset --iterations 1000 --out runs_agent/baseline

# Features + largeurs v2 + execution
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
  --dataset runs/general_dataset --iterations 1000 \
  --features-v2 --widths-v2 --execution-model \
  --execution-failure-probability 0.02 \
  --out runs_agent/lp_v6_full_v2
```

Les flags sont dans `config.json` et dans `checkpoint["env"]`; le checkpoint
contient aussi `n_features`, `action_head_sizes`, `features_v2`, `widths_v2`,
`execution_model`. `status.json` et chaque ligne de `log.jsonl` exposent les
trois flags pour les ablations.

## 8. Tests

### 8.1 Commandes

```bash
cd /tmp/opencode/lp_agents/integration_core

/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_integration_core.py -q
# 26 passed in 4.0s

/home/legrandmonarqque/mg2/bin/python -m pytest -q
# 431 passed, 3 skipped, 420 subtests passed in 25.0s
```

`python -m compileall meteora_lp scripts/train_general.py tests/test_integration_core.py`
passe.

### 8.2 Couverture des 26 tests

- **Compatibilite par defaut** : defauts, shapes, noms, digest SHA-256 d'un
  rollout de 8 pas identique a l'ancienne version, absence de champs `exec_*`,
  ancien checkpoint recharge.
- **Features v2** : `n_features` = 81 / 84, `feature_names`, blocs one-hot,
  valeurs finies, HardTokenEnv, `LocalVecEnv`, rollout PPO avec dimension lue
  depuis l'env.
- **Largeurs v2** : `[1,3,5,10,25,48,70,70]` sur GTA6, ouverture 1 bin
  exactement 1 bin, 0.5 % exactement 3 bins, legacy inchange.
- **Execution** : surcout de slippage exact vs legacy, champs `info`, echec
  atomique avec et sans frais, close avec remboursement de loyer, close echoue
  conserve la position, reposition garde un seul loyer de position, claim
  externe tarife, claim echoue ne credite pas les frais.
- **Smoke training** : 2 iterations sur un dataset JSON temporaire avec
  `features_v2=True`, `widths_v2=True`; checkpoint 84 colonnes, tete largeur
  8, `log.jsonl` 2 lignes, `status.json` coherent.

### 8.3 Smoke CLI execute

```bash
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
  --dataset runs_agent/cli_smoke_dataset.json \
  --iterations 2 --n-envs 2 --n-workers 1 \
  --d-model 16 --n-layers 1 --n-heads 2 --ff-dim 32 \
  --features-v2 --widths-v2 --execution-model --execution-slippage-bps 5 \
  --out runs_agent/cli_smoke
```

Resultat : `features=84`, checkpoint `n_features=84`,
`action_head_sizes=[3,8,5,3]`, `in_proj=(16,84)`, `heads.1=(8,16)`, flags
`features_v2/widths_v2/execution_model=True` dans le checkpoint et
`config.json`.

Un second smoke sans flag donne `features=35`, `action_head_sizes=[3,5,5,3]`,
`in_proj=(16,35)` : le defaut reste legacy.

## 9. Risques et limites

1. **Checkpoints v2** : un modele v2 ne se charge pas dans un modele legacy.
   Les scripts d'evaluation non modifies (`evaluate.py`,
   `evaluate_selected.py`) construisent encore `N_FEATURES` et les tetes
   legacy ; utiliser `ckpt["n_features"]` et `ckpt["action_head_sizes"]` pour
   une evaluation v2 (snippet dans `INTEGRATION.md`).
2. **Normalisation v2 non ajustee** : les echelles par defaut sont des priors.
   Pour un entrainement long, ajuster sur le train et sauvegarder les stats.
3. **Bins locaux** : `liq_hhi` et `liq_total_value_log` sont calcules dans
   `active +/- 128`. Les bins sont un snapshot statique, pas un historique.
4. **Fee yield brut** : `fee_yield_*` ne represente pas la part reelle de
   l'agent ; le modele de frais de l'env reste la reference pour le reward.
5. **Execution atomique** : pas d'atterrissage partiel d'un bundle, pas de
   MEV/Jito, pas de congestion liee a la priority fee, CU statiques.
6. **Slippage** : perte sur le notionnel (derive de prix), pas un impact AMM.
   Le notionnel d'un open est la valeur du wallet avant depot ; les arrondis de
   `Position.deposit` peuvent reduire le montant effectif.
7. **Echec par defaut a 0** : le mode est deterministe pour l'entrainement.
   Une evaluation realiste doit activer `execution_failure_probability=0.02`
   (ou plus) et comparer les scenarios de priority fee.
8. **Claim externe** : si un claim echoue, les frais externes de la bougie ne
   sont pas credites (ils ne sont pas reportes). Avec le defaut a 0 echec, le
   cas ne se produit pas.
9. **Largeurs 20 % / 35 %** : plafonnees a 70 bins (~15 % sur GTA6). Le
   multi-position est necessaire pour couvrir davantage.
10. **Performance** : features v2 coute ~0.15 ms/decision avec 81 bins ;
    l'execution ajoute quelques appels Python par action ou claim.
11. **Scripts legacy** : `baselines.py`, `simulate_fixed_range.py` et
    `live_paper.py` utilisent `WIDTH_PCTS` legacy. Avec `widths_v2=True`, leurs
    indices de largeur ne signifient plus la meme chose (0 = 1 bin au lieu de
    2 %). Ne pas melanger ces scripts et le mode v2 sans adaptation.
12. **`init_checkpoint` v2** : le chargement est strict ; un checkpoint
    incompatible leve une erreur de shape PyTorch (pas de warm-start partiel).

## 10. Ce qui reste

- **Predictive** : tete auxiliaire de prevision non branchee dans PPO.
- **Multi-position** : 2 slots, allocations 25/50/75/100 %,
  `_apply_action_v2`, `Position.withdraw_fraction`.
- **Retrait partiel** : 25/50/75/100 %, `withdraw_shares`, conservation des
  frais pendants.
- **7 tetes factorisees** : masquage conditionnel dans `ppo.py` et adaptation
  de `hard_env.py`.
- **Normalisation v2 ajustee** et sauvegarde des statistiques.
- **Evaluation v2** : mettre a jour les scripts d'evaluation et de live paper.
- **Calibration execution** : taux d'echec, priority fee et slippage reels.
- **Bins historiques** : remplacer le snapshot statique par un historique.

## 11. Reproductibilite

```bash
cd /tmp/opencode/lp_agents/integration_core

# Tests dedies
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_integration_core.py -q

# Suite complete
/home/legrandmonarqque/mg2/bin/python -m pytest -q

# Smoke CLI v2
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
  --dataset runs_agent/cli_smoke_dataset.json \
  --iterations 2 --n-envs 2 --n-workers 1 \
  --d-model 16 --n-layers 1 --n-heads 2 --ff-dim 32 \
  --features-v2 --widths-v2 --execution-model --execution-slippage-bps 5 \
  --out runs_agent/cli_smoke

# Smoke CLI defaut
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
  --dataset runs_agent/cli_smoke_dataset.json \
  --iterations 1 --n-envs 2 --n-workers 1 \
  --d-model 16 --n-layers 1 --n-heads 2 --ff-dim 32 \
  --out runs_agent/cli_default_smoke
```

Les sorties sont dans `runs_agent/`. Aucun processus du projet principal n'a
ete lance, arrete ou modifie.
