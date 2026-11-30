# Integration coeur : features v2, largeurs v2, execution

Statut : **integre et teste** dans la copie `/tmp/opencode/lp_agents/integration_core`.
Les trois modes sont derriere des flags, desactives par defaut. Le comportement
historique et les checkpoints existants restent compatibles.

## 1. Vue d'ensemble

| Flag `EnvConfig` | Effet | Dimension d'entree |
|---|---|---:|
| aucun | comportement historique (19 features + 16 one-hot) | **35** |
| `features_v2=True` | + 46 features de `features_v2.py` | **81** |
| `widths_v2=True` | + 3 largeurs (1 bin, 0.5 %, 1 %) dans le one-hot | **38** |
| les deux | 19 + 46 + 19 | **84** |

`n_features` et `feature_names` sont exposes par chaque environnement
(`LPEnv` et `HardTokenEnv`). `feature_dim(EnvConfig)` et
`action_head_sizes(EnvConfig)` donnent les memes valeurs sans instancier d'env.

## 2. Fichiers modifies

| Fichier | Modification |
|---|---|
| `meteora_lp/env.py` | `EnvConfig`, layout, features v2, largeurs v2, execution |
| `meteora_lp/hard_env.py` | claim des frais externes en mode execution |
| `meteora_lp/vec_env.py` | dimensions lues depuis l'env (`n_features`, tetes) |
| `meteora_lp/ppo.py` | dimension d'entree et tetes dynamiques, metadonnees checkpoint |
| `meteora_lp/model.py` | `head_sizes` optionnel (defaut legacy) |
| `scripts/train_general.py` | flags CLI et stockage dans la config |
| `tests/test_integration_core.py` | 26 tests d'integration |

Aucune modification de `features_v2.py`, `actions_v2.py`, `execution.py`, des
datasets, des checkpoints ou du training en cours.

Dependance de merge : `env.py` importe desormais `meteora_lp.features_v2`,
`meteora_lp.actions_v2` et `meteora_lp.execution`. Ces trois modules doivent
etre presents dans la branche cible (ils le sont deja dans les copies agents).

## 3. Configuration

Nouveaux champs de `EnvConfig` (tous optionnels, defauts compatibles) :

```python
features_v2: bool = False
widths_v2: bool = False
execution_model: bool = False
execution_failure_probability: float = 0.0
execution_slippage_bps: float = 10.0
execution_retry_attempts: int = 2
execution_charge_fee_on_failure: bool = True
```

`execution_failure_probability=0.0` par defaut : l'execution est deterministe
pour l'entrainement. Pour une evaluation realiste :

```python
EnvConfig(execution_model=True, execution_failure_probability=0.02)
```

ou CLI : `--execution-failure-probability 0.02`.

## 4. Features v2

### 4.1 Layout du vecteur

`window()` retourne toujours `(ctx, n_features)`. Une ligne est :

```text
[ 19 features v1 ][ 46 features v2 si features_v2 ][ one-hot action (16 ou 19) ]
```

`env.feature_names` contient les noms des 19 + 46 + 16/19 colonnes. Les noms des
features v2 sont exactement `FEATURE_NAMES_V2` (ordre de `features_v2.py`).
Quelques noms existent dans les deux blocs (par exemple `in_range`) : ce sont
des colonnes distinctes, la position dans le vecteur fait foi.
Les valeurs v2 sont normalisees avec `normalize_features(..., stats=None)` :
normalisation par defaut (echelles metier, clip a +/-5). Aucune statistique
n'est ajustee sur les donnees dans cette passe ; pour un entrainement long, il
est recommande de fournir des statistiques ajustees sur le train uniquement.

### 4.2 Conversions d'unites

L'environnement travaille en unites brutes :

```text
scale_token = 10 ** cfg.token_decimals
price_sol   = p_ext * scale_token / 1_000_000_000
token_human = token_raw / scale_token
sol_human   = lamports / 1_000_000_000
```

`MarketState`, `PoolState` et `PositionState` sont construits dans
`LPEnv._features_v2_block` a chaque decision (`equity`, wallet, position, frais
pendants/reclames, PnL vs HODL, age de la position, cout d'entree).

### 4.3 Bins

Pour eviter de parcourir des milliers de bins a chaque pas, seuls les bins dans
`active_bin +/- 128` sont transmis. Consequences :

- `liq_near_frac` (rayon 10) reste exact ;
- `liq_hhi` et `liq_total_value_log` deviennent des mesures **locales** au-dela
  de la fenetre ;
- le snapshot de bins reste statique (comme dans le module features).

Cout mesure : environ 0.15 ms par decision avec 81 bins renseignes, soit
environ 5 a 10 s par iteration pour 128 envs x 288 decisions. Le cout est nul
quand `features_v2=False`.

## 5. Largeurs v2

### 5.1 Constantes

`WIDTH_PCTS` (module) reste **legacy** : `(2 %, 5 %, 10 %, 20 %, 35 %)`, pour ne
pas casser `baselines.py`, `simulate_fixed_range.py`, `evaluate_selected.py` et
les checkpoints existants. Les largeurs v2 viennent de `actions_v2.py` :

```python
WIDTH_PCTS_V2 = (None, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35)
# None = 1 bin
```

`env.width_pcts` et `width_pcts(cfg)` renvoient la table active.
`ACTION_HEAD_SIZES` reste `(3, 5, 5, 3)` ; `ACTION_HEAD_SIZES_V2` vaut
`(3, 8, 5, 3)` et `action_head_sizes(cfg)` choisit selon le flag.

### 5.2 Traduction en bins

```text
1 bin (index 0) : 1
pct (index 1..7) : ceil(log1p(pct) / log1p(bin_step / 1e4))
plafond          : 70 bins
```

Sur GTA6 (`bin_step=20`, `active_id=-4537`) :

| Index | Largeur | Bins | Bornes centre |
|---:|---|---:|---|
| 0 | 1 bin | 1 | `[-4537, -4537]` |
| 1 | 0.5 % | 3 | `[-4538, -4536]` |
| 2 | 1 % | 5 | `[-4539, -4535]` |
| 3 | 2 % | 10 | `[-4541, -4532]` |
| 4 | 5 % | 25 | `[-4549, -4525]` |
| 5 | 10 % | 48 | `[-4560, -4513]` |
| 6 | 20 % | 70 (plafond) | `[-4571, -4502]` |
| 7 | 35 % | 70 (plafond) | `[-4571, -4502]` |

En mode legacy, GTA6 donne `[10, 25, 48, 70, 70]` : le minimum de 2 bins et
l'absence de 1 bin / 0.5 % sont conserves a l'identique.

### 5.3 Non inclus dans cette passe

`actions_v2.py` fournit aussi le multi-position (2 slots), le retrait partiel
(25/50/75/100 %), les allocations de capital et les 7 tetes factorisees. Ils ne
sont **pas** branches ici : l'env conserve une seule position, 4 tetes d'action
et `keep/reposition/withdraw`. Les largeurs 20 % et 35 % saturent a 70 bins.
Ce sera la phase 2 (voir section 9).

## 6. Modele d'execution

Active par `execution_model=True`. Les couts viennent de
`meteora_lp/execution.py` et utilisent le `FeeModel` de l'env (priority fee,
signature fee).

### 6.1 Actions

| Action env | Bundle simule | Couts |
|---|---|---|
| open | `simulate_open` | tx + loyer position + loyers BinArray + slippage |
| reposition | `simulate_reposition` | tx close+open + loyers BinArray + slippage ; loyer position net 0 |
| withdraw | `simulate_withdraw` | tx close (+ claim inclus) ; loyer position rembourse |
| frais externes `HardTokenEnv` | `simulate_claim` | tx claim |

Le reposition modelise le **claim-compound** : le bundle de fermeture contient
`claim_fee`, et le depot suivant rede pose les frais dans la nouvelle position.
Il n'y a pas d'action `compound` separee dans l'environnement.

### 6.2 Comptabilite

- `gas -= cash_cost_lamports + slippage_lamports` en cas de succes ;
- `rent_locked += rent_paid - rent_refunded - sunken_rent` ;
- loyer de position remboursable, loyers BinArray irrecuperables ;
- en cas d'echec, **aucun changement de position** (bundle atomique) ; les
  frais des tentatives sont debites si `execution_charge_fee_on_failure=True` ;
- le RNG d'execution est separe du RNG de marche
  (`default_rng(seed + 1_000_003)`), donc activer l'execution ne change pas la
  trajectoire de prix. Deux runs avec la meme seed restent deterministes.

Les couts passent par `gas`, donc `_costs_flow` et la recompense
(`hedged`/`pnl`/`breakeven`) les comptent automatiquement, sans double comptage.
`info` expose `exec_action`, `exec_success`, `exec_cost_sol`,
`exec_tx_fee_sol`, `exec_slippage_sol`, `exec_sunken_rent_sol`,
`exec_attempts`, `exec_failed_attempts`, `exec_latency_ms`, `exec_error`, et
pour les frais externes `claim_exec_success`, `claim_exec_cost_sol`,
`claim_exec_tx_fee_sol`, `claim_exec_error`.

### 6.3 Limites de l'execution

- atomicite supposee du bundle (pas d'atterrissage partiel) ;
- pas de MEV/Jito, pas de congestion dependante de la priority fee ;
- slippage = derive de prix sur le notionnel, pas un impact AMM ;
- CU statiques (`chain.py`) ;
- le fallback de depot vide tarife un close simple, cas en pratique inatteignable.

## 7. Utilisation

### 7.1 Python

```python
from meteora_lp.env import EnvConfig, LPEnv, feature_dim
from meteora_lp.model import LPTransformer

cfg = EnvConfig(features_v2=True, widths_v2=True, execution_model=True)
env = LPEnv(cfg)
obs = env.reset(seed=0)                 # (ctx, 84)
print(env.n_features, len(env.feature_names), feature_dim(cfg))  # 84 84 84

model = LPTransformer(env.n_features, head_sizes=env.action_head_sizes)
```

### 7.2 CLI

```bash
# Baseline historique (comportement inchange)
python scripts/train_general.py --dataset runs/general_dataset \
  --iterations 1000 --out runs_agent/lp_v6_baseline

# Features v2 seules
python scripts/train_general.py --dataset runs/general_dataset \
  --features-v2 --out runs_agent/lp_v6_features_v2

# Largeurs v2 seules (1 bin / 0.5 % disponibles)
python scripts/train_general.py --dataset runs/general_dataset \
  --widths-v2 --out runs_agent/lp_v6_widths_v2

# Les deux + execution realiste
python scripts/train_general.py --dataset runs/general_dataset \
  --features-v2 --widths-v2 --execution-model \
  --execution-failure-probability 0.02 --execution-slippage-bps 10 \
  --out runs_agent/lp_v6_full_v2
```

Les flags sont stockes dans `config.json` et dans le checkpoint
(`ckpt["env"]["features_v2"]`, etc.). Le checkpoint contient aussi
`n_features`, `action_head_sizes`, `features_v2`, `widths_v2`,
`execution_model`.

### 7.3 Evaluation d'un checkpoint v2

Les scripts `evaluate.py` / `evaluate_selected.py` ne sont pas modifies dans
cette passe : ils construisent encore le modele avec `N_FEATURES` et les tetes
legacy. Pour evaluer un checkpoint v2, utiliser les metadonnees du checkpoint :

```python
ckpt = torch.load(path, map_location="cpu", weights_only=False)
cfg = EnvConfig(**ckpt["env"])
model = LPTransformer(ckpt["n_features"], head_sizes=tuple(ckpt["action_head_sizes"]))
model.load_state_dict(ckpt["model"])
```

## 8. Compatibilite des checkpoints

| Cas | Compatible | Raison |
|---|---|---|
| Ancien checkpoint, config sans nouveaux champs | oui | defauts `False`, `N_FEATURES=35`, tetes `(3,5,5,3)` |
| Ancien checkpoint charge avec `init_checkpoint` et flags par defaut | oui | memes shapes |
| Checkpoint `widths_v2=True` | nouveau modele 38 | tete largeur 8, one-hot 19 |
| Checkpoint `features_v2=True` | nouveau modele 81 | `in_proj` 46 colonnes de plus |
| Ancien checkpoint charge avec `features_v2=True` | non | `in_proj` et one-hot incompatibles |

Le test de compatibilite par defaut verifie un digest SHA-256 d'un rollout de
8 pas **bit a bit identique** a la version d'avant integration, et un
`load_state_dict` d'un modele historique.

## 9. Ce qui reste (phase 2)

1. **Predictive** : tete auxiliaire / modele de prevision (`predictive.py`) non
   branchee dans PPO ; aucun changement de loss ni de modele ici.
2. **Multi-position** : `actions_v2.MAX_POSITIONS=2`, allocations 25/50/75/100 %,
   `_apply_action_v2` et `Position.withdraw_fraction` non integres.
3. **Retrait partiel** : 25/50/75/100 % non integre ; necessite
   `withdraw_shares` et une methode `Position.withdraw_fraction` (hors perimetre).
4. **7 tetes factorisees** : l'env garde 4 tetes ; `ppo.log_prob_and_entropy`
   devra masquer les tetes inactives.
5. **Normalisation v2 ajustee** : stats mediane/IQR a sauvegarder a cote du
   checkpoint (train uniquement).
6. **Evaluation v2** : mettre a jour `evaluate.py`, `evaluate_selected.py`,
   `live_paper.py` et `simulate_fixed_range.py` pour lire `n_features` et
   `action_head_sizes` du checkpoint.
7. **Calibration execution** : mesurer le taux d'echec reel et la priority fee
   sur les transactions du benchmark, puis remplacer les priors.
8. **Bins historiques** : le snapshot de liquidite reste statique ; un vrai
   historique par bin ameliorerait `liq_*` et le fee yield.

## 10. Tests

```bash
cd /tmp/opencode/lp_agents/integration_core
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_integration_core.py -q
# 26 passed

/home/legrandmonarqque/mg2/bin/python -m pytest -q
# 431 passed, 3 skipped, 420 subtests passed
```

Couverture des 26 tests : defauts et digest legacy, ancien checkpoint,
layouts et noms pour les 4 combinaisons de flags, HardTokenEnv, LocalVecEnv,
rollout PPO dynamique, GTA6 1 bin / 0.5 %, execution open/close/reposition,
echec atomique, claim externe, smoke training 2 iterations avec checkpoint.
