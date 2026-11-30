# AGENT_REPORT - `integration_predictive`

Branchement de la tete auxiliaire predictive (`meteora_lp/predictive.py`) dans
`LPTransformer` et dans la boucle PPO, derriere des flags desactives par defaut.

Statut : **integre et teste** dans
`/tmp/opencode/lp_agents/integration_predictive`. Aucun fichier de
`runs/`, `models/`, `vendor/` n'a ete modifie. Le training du projet principal
n'a pas ete touche.

## 0. Resume

- `PredictiveHead` est attachee au transformer en option (`predictive_config`) et
  lit le latent post-`model.norm`.
- Les labels futurs (volume 5/15/60 min, volatilite, fee yield par bin, crash)
  sont construits pendant `collect_rollouts` depuis les `info` de l'environnement,
  avec un alignement causal strict.
- `ppo_update` ajoute `predictive_coef * predictive_loss` a la loss PPO, masque
  les labels `NaN`/manquants et journalise les losses par famille et l'AUC crash.
- CLI : `--predictive-head`, `--predictive-coef`, `--predictive-horizons`, plus
  les horizons fee/crash, la grille de bins et le detachement du latent.
- Defaut inchange : pas de tete, pas de loss, `state_dict` et checkpoints legacy
  identiques. Les anciens checkpoints se chargent toujours.
- `tests/test_integration_predictive.py` : **34 tests**, suite complete :
  **465 passed, 3 skipped, 420 subtests**.

## 1. Fichiers

| Fichier | Modification |
|---|---|
| `meteora_lp/env.py` | `EnvConfig.predictive_head` ; `info` expose `price`, `tvl_sol`, `bin_step`, `flow_sol`, `flow_swaps`, et `economic_fee_rate` (`observed_fee_rate` en mode hard) |
| `meteora_lp/model.py` | `predictive_config` optionnel ; sous-module `predictive_head` ; `forward(..., return_hidden=True)` ; `load_state_dict` tolerant aux cles predictives |
| `meteora_lp/ppo.py` | champs `TrainConfig` ; `predictive_config_from_train` ; `predictive_targets_from_series` ; labels dans `collect_rollouts` ; loss/logs dans `ppo_update` ; wiring `train()` et checkpoint |
| `scripts/train_general.py` | flags CLI predictifs et parsing des listes/plages d'entiers |
| `tests/test_integration_predictive.py` | 34 tests d'integration |
| `runs_agent/predictive_cli_smoke/` | artefacts du smoke CLI (config, log, checkpoint) |

`meteora_lp/predictive.py`, `features_v2.py`, `actions_v2.py`, `execution.py`,
`vec_env.py`, `hard_env.py` ne sont pas modifies.

## 2. Configuration

### 2.1 Flags

`EnvConfig` :

```python
predictive_head: bool = False
```

Le flag env documente l'instrumentation des rollouts et est force a `True` par
`train()` quand `TrainConfig.predictive_head=True`, pour que `config.json` et le
checkpoint restent coherents. `info` expose de toute facon les champs necessaires
(cout negligeable, aucune modification des features ni de la recompense).

`TrainConfig` :

```python
predictive_head: bool = False
predictive_coef: float = 0.1
predictive_horizons: tuple[int, ...] = (1, 3, 12)   # volume + volatilite, en decisions
predictive_fee_offsets: tuple[int, ...] = tuple(range(-6, 7))
predictive_fee_horizon: int = 12
predictive_crash_horizon: int = 12
predictive_crash_drawdown: float = 0.05
predictive_hidden: int = 128
predictive_detach_latent: bool = True
```

Les horizons par defaut correspondent a 5 / 15 / 60 minutes avec
`minutes_per_decision=5`. `predictive_horizons` s'applique au volume et a la
volatilite.

### 2.2 CLI

```bash
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
    --dataset runs/general_dataset \
    --iterations 1000 \
    --predictive-head \
    --predictive-coef 0.1 \
    --predictive-horizons 1,3,12 \
    --out runs_agent/lp_v6_predictive
```

Options :

| Option | Defaut | Effet |
|---|---:|---|
| `--predictive-head` | off | active tete + loss |
| `--predictive-coef` | `0.1` | poids de la loss auxiliaire |
| `--predictive-horizons` | `1,3,12` | volume/volatilite, listes `a,b,c` ou plages `-6:6` |
| `--predictive-fee-horizon` | `12` | horizon du fee yield |
| `--predictive-fee-offsets` | `-6:6` | grille de bins relative |
| `--predictive-crash-horizon` | `12` | horizon du label crash |
| `--predictive-crash-drawdown` | `0.05` | seuil de drawdown du crash |
| `--predictive-hidden` | `128` | largeur du tronc de la tete |
| `--predictive-train-latent` | off | ne detache pas le latent : la loss regularise le transformer |

`train()` verifie que `max(horizons) <= env_cfg.decisions` et leve une erreur
explicite sinon.

## 3. Modele

```python
model = LPTransformer(
    n_features,
    d_model=384,
    ...,
    predictive_config=PredictiveConfig(...),  # ou dict du checkpoint
)
```

- `model.predictive_head is None` par defaut : aucun parametre, aucune cle
  `predictive_head.*` dans le `state_dict`.
- Activee, la tete est un sous-module `PredictiveHead(d_model, config)`.
- `model(seq, return_hidden=True)` retourne `(logits, value, hidden)` ou
  `hidden = model.norm(encoder(...))`, shape `[B, L, d_model]`.
- La tete ne participe pas a l'action : modifier ses poids ne change ni les
  logits ni la valeur (teste).
- `load_state_dict` ignore les cles `predictive_head.*` quand le modele courant
  n'a pas de tete, ce qui permet aux scripts d'evaluation historiques de charger
  un checkpoint predictif sans modification.

Shapes, pour `B` environnements et `L` decisions :

| Element | Shape |
|---|---|
| `hidden` (latent) | `[B, L, d_model]` |
| `volume` | `[B, L, 3]` (5 / 15 / 60 min) |
| `volatility` | `[B, L, 3]` |
| `fee_yield` | `[B, L, 13]` (offsets `-6..+6`) |
| `crash_logit` / `crash_prob` | `[B, L]` |

Parametres de la tete : 69 140 pour `d_model=384, hidden=128` (environ 1 % d'un
transformer de 7 M) ; 35 860 pour `d_model=128, hidden=128`.

## 4. Labels et causalite

### 4.1 Source dans le rollout

`collect_rollouts` enregistre a chaque pas :

- `prices[:, t+1] = info["price"]` (prix externe a la decision `t+1`, en SOL par token) ;
- `interval_volume[:, t] = info["flow_sol"]` (volume de l'intervalle `(t, t+1]`) ;
- `tvl_sol`, `bin_step`, `economic_fee_rate` au premier pas de l'episode.

`flow_sol` est le volume « actif » : volume observe du dataset dans
`HardTokenEnv`, volume simule dans `LPEnv`. C'est celui qui pilote les features
et les frais ; utiliser `volume_sol` (volume interne du pool) donnerait des
labels nuls dans le mode hard ou `turnover_fixed=0`.

### 4.2 Alignement

`predictive_targets_from_series` appelle `predictive.forward_labels` sur la serie
de prix aux decisions, avec la serie de volume decalee d'un cran
(`volume_series[:, 0] = NaN`). Pour une decision `t` et un horizon `h` :

```text
volume[t, h]     = log1p(100 * sum(volume_interval[t : t+h]) / tvl_sol)
volatility[t, h] = log1p(100 * sqrt(sum_{i=t}^{t+h-1} r_i^2))
fee_yield[t, k]  = label calcule sur les intervalles t .. t+h_fee-1, base = prix[t]
crash[t]         = 1{ drawdown sur t+1 .. t+h_crash >= crash_drawdown }
```

Tous les labels a `t` portent donc sur des intervalles **strictement posterieurs**
a la decision `t`. Les tests verifient qu'une modification du volume futur ne
change pas les labels passes, et qu'une modification de `prices[:, 1]` ne change
pas les labels a `t >= 2`.

### 4.3 Prix initial

`reset` ne renvoie pas le prix initial (seulement l'observation), et le
`VecEnv` multiprocessus ne transmet pas d'info de reset. `prices[:, 0]` reste
donc `NaN` : les labels de volatilite, fee yield et crash de la **premiere**
decision sont `NaN` et masques (1 position sur `decisions+1`). Le label de volume
de la position 0 reste valide, car il ne depend pas du prix. Aucun prix passe
n'est utilise comme entree : le latent a `t` ne voit que `feats <= t`, et les
labels futurs ne sont jamais injectes dans l'observation.

### 4.4 Masquage

`PredictiveMasks` est derive de `isfinite(target)`. Les losses ignorent :

- les `NaN`/`inf` de fin de serie (futur indisponible) ;
- les fenetres sans volume total (fee yield non defini) ;
- les labels crash/volatilite manquants ;
- les masques explicites passes a `predictive_loss` (padding, etc.).

Une famille entierement masquee contribue exactement `0`, avec un graphe valide
(`prediction.sum() * 0`), donc pas de `NaN` dans la loss totale.

## 5. Loss PPO

Dans `ppo_update`, quand `cfg.predictive_head=True` :

```text
loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
     + predictive_coef * predictive_loss
```

avec, par defaut :

```text
predictive_loss = 1.0 * Huber(volume)
                + 0.5 * Huber(volatility)
                + 0.5 * Huber(fee_yield)
                + 0.2 * BCEWithLogits(crash)
```

Le latent est detache par defaut (`predictive_detach_latent=True`) : la tete
apprend sans modifier le transformer. `--predictive-train-latent` laisse le
gradient remonter dans `in_proj` / l'encodeur ; un test verifie que le gradient
sur `in_proj.weight` est nul en mode detache et non nul en mode attache (avec un
avantage PPO nul pour isoler la loss predictive).

Logs ajoutes dans chaque enregistrement `log.jsonl` :

| Cle | Sens |
|---|---|
| `pred_loss` | loss auxiliaire totale |
| `pred_volume_loss` | Huber volume |
| `pred_vol_loss` | Huber volatilite |
| `pred_fee_loss` | Huber fee yield |
| `pred_crash_loss` | BCE crash |
| `pred_crash_auc` | AUC crash sur les minibatchs, `null` si une seule classe |
| `label_valid_volume` | fraction de labels volume valides |
| `label_valid_volatility` | fraction de labels volatilite valides |
| `label_valid_fee_yield` | fraction de labels fee valides |
| `label_valid_crash` | fraction de labels crash valides |
| `label_crash_rate` | taux de crash observe dans les labels |

`pred_crash_auc` est une moyenne sur les minibatchs de l'update ; elle peut etre
bruyante et vaut `null` quand aucune paire positive/negative n'est disponible.

## 6. Checkpoints

Le checkpoint de `train()` contient en plus :

```python
"predictive_head": True/False,
"predictive_config": {...} | None,
```

et `model.state_dict()` contient `predictive_head.*` uniquement si la tete est
activee.

| Cas | Comportement |
|---|---|
| Ancien checkpoint -> nouveau modele sans tete | inchange, `load_state_dict` strict |
| Ancien checkpoint -> nouveau modele avec tete | poids transformer charges, tete initialisee (via `init_checkpoint`) |
| Checkpoint predictif -> modele predictif meme config | round-trip exact |
| Checkpoint predictif -> modele sans tete | cles `predictive_head.*` ignorees (evaluation legacy possible) |
| Checkpoint predictif -> tete de config differente | cles de tete de shape incompatible ignorees par `_load_init_state`, le reste doit correspondre |

Reconstruction pour l'evaluation :

```python
ckpt = torch.load("runs_agent/lp_v6_predictive/latest.pt", map_location="cpu", weights_only=False)
model = LPTransformer(
    ckpt["n_features"],
    max_len=ckpt["train"]["decisions"] + 1,
    d_model=ckpt["train"]["d_model"],
    n_heads=ckpt["train"]["n_heads"],
    n_layers=ckpt["train"]["n_layers"],
    ff_dim=ckpt["train"]["ff_dim"],
    head_sizes=tuple(ckpt["action_head_sizes"]),
    predictive_config=ckpt["predictive_config"],  # None si desactive
)
model.load_state_dict(ckpt["model"])
```

## 7. Tests

Commandes et resultats dans cette copie :

```bash
cd /tmp/opencode/lp_agents/integration_predictive
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_integration_predictive.py -q
# 34 passed

/home/legrandmonarqque/mg2/bin/python -m pytest -q
# 465 passed, 3 skipped, 420 subtests passed
```

Couverture des 34 tests :

- defauts : flags off, aucun parametre/cle de tete, forward a 2 sorties,
  `collect_rollouts` sans payload predictif, stats PPO historiques ;
- attachement : shapes de la tete, equivalence du latent avec
  `TransformerLatentAdapter`, entrees `NaN` -> sorties finies, poids de la tete
  sans effet sur logits/valeur ;
- labels : shapes, masques, volume = somme future, causalite volume/prix,
  positions finales masquees, crash sur une chute connue, fee yield positif ;
- loss : cibles hors masque ignorees, `NaN` ignores, famille masquee -> 0 ;
- rollout : `info` contient `price`/`tvl_sol`/`bin_step`/`flow_sol`, labels
  construits, stats de couverture ;
- PPO : logs `pred_*`, gradient de la tete, `predictive_coef=0` ne modifie pas la
  tete, detachement du latent controle le gradient du transformer ;
- checkpoints : round-trip, ancien checkpoint -> modele predictif, checkpoint
  predictif -> modele legacy, reset des tetes de shape incompatible, chargement
  du vrai `runs/lp_v6_general_stage2/latest.pt` ;
- smoke training 2 iterations avec `predictive_head=True`, 1 iteration sans
  tete, reconstruction du checkpoint ;
- CLI : parsing `1,3,12`, `-6:6`, plages inversees, erreurs ;
- config : construction `PredictiveConfig` et horizon trop court -> `ValueError`.

Smoke CLI reel (dataset `runs/general_dataset`, 2 iterations, CPU/GPU selon
disponibilite, `d_model=32`, `hidden=32`, 2 envs) :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
    --dataset runs/general_dataset --iterations 2 --n-envs 2 --n-workers 1 \
    --epochs 1 --minibatch-envs 2 --d-model 32 --n-layers 1 --n-heads 4 \
    --ff-dim 64 --predictive-head --predictive-coef 0.1 \
    --predictive-horizons 1,3,12 --predictive-hidden 32 \
    --per-token-limit 4 --reward-clip 50 \
    --out runs_agent/predictive_cli_smoke
```

Artefacts : `runs_agent/predictive_cli_smoke/{config.json,log.jsonl,status.json,latest.pt}`.
Exemple d'iteration 2 : `pred_loss=3.02`, `pred_volume_loss=1.40`,
`pred_vol_loss=0.81`, `pred_fee_loss=2.15`, `pred_crash_loss=0.69`,
`pred_crash_auc=0.431`, couverture volume 0.98, volatilite 0.98,
fee 0.96, crash 0.96.

Un smoke multiprocessus `VecEnv` (4 envs, 2 workers, spawn) a aussi ete execute
manuellement : les labels sont transmis et construits correctement. Il n'est pas
dans la suite pytest pour eviter la fragilite du spawn.

## 8. Risques et limites

1. **Poids de la loss** : `pred_loss` est de l'ordre de 0.1 a 3 selon les
   familles ; avec `predictive_coef=0.1` elle peut dominer la value loss. Le
   latent est detache par defaut pour proteger la politique. Surveiller
   `policy_loss`, `approx_kl`, l'entropie et le PnL ; commencer a 0.05-0.1 et
   augmenter seulement si les metriques de prevision s'ameliorent sans degrader
   le PnL. Le clipping global (`max_grad_norm`) inclut les gradients de la tete :
   un gradient predictif fort peut reduire l'update de politique, d'ou l'interet
   du detachement et d'un coefficient faible.
2. **Labels synthetiques / proxy** : le fee yield par bin suppose une liquidite
   uniforme sur la grille (comme `predictive.py`) et n'inclut ni IL ni cout
   d'entree. Ce n'est pas un PnL net ; c'est un signal de classement.
3. **Taux de frais scalaire** : `forward_labels` prend un seul `fee_rate` par
   episode (valeur du premier pas). Dans `HardTokenEnv`, `observed_fee_rate` est
   constant par episode ; dans `LPEnv`, les frais variables evoluent et ne sont
   pas representes dans les labels. Les labels restent un proxy.
4. **Volume** : `flow_sol` est le volume observe dans `HardTokenEnv` (dataset) et
   le volume simule dans `LPEnv`. La qualite des labels depend donc du processus
   de volume de l'environnement ; un dataset avec volume 24h filtre peut avoir
   des fenetres a volume nul (fee yield `NaN`, masque).
5. **Fuite temporelle** : l'alignement est strict et teste. Le prix initial
   n'etant pas expose par `reset`, la premiere decision masque volatilite, fee et
   crash (volume reste valide). Ne jamais injecter les labels ou les sorties de
   la tete dans `feats` sans une phase C dediee et un reentrainement.
6. **Echelle des cibles** : la tete est entrainee directement sur les labels
   `log1p` non standardises. Les checkpoints de `scripts/train_predictive.py`
   utilisent un `TargetScaler` et ne sont **pas** directement compatibles en
   warm start ; il faudrait appliquer le scaler aux cibles (ou ajouter un
   `TargetScaler` dans l'integration) avant de charger ces poids.
7. **Crash non calibre** : l'AUC est un critere de rang, pas une probabilite
   calibree ; `pred_crash_auc` peut etre `null` avec peu de positifs. Le label
   crash est construit sur les prix de decision (pas les meches intra-bougie),
   donc il peut sous-estimer un crash bref. Une calibration
   (temperature/isotonic) reste necessaire avant un seuil de risque.
8. **Checkpoints** : activer la tete change le `state_dict` (environ 69 k
   parametres a `d_model=384`). Les checkpoints predictifs se chargent dans un
   modele legacy en ignorant la tete, mais un modele predictif doit etre
   reconstruit avec la meme config (`d_model`, horizons, grille) pour la
   reutiliser.
9. **Pas de conditioning** : la tete n'influence pas encore l'action. Le gating
   (crash, fee yield, largeur) est une etape separee, a A/B tester, pas un effet
   automatique de cette integration.
10. **Cout** : une passe avant supplementaire de la tete par minibatch, un AUC
    par minibatch et la construction numpy des labels par rollout (lineaire en
    `n_envs x decisions`). Le surcout est faible (tete de 69 k parametres) mais
    non nul ; `predictive_coef=0` construit encore le graphe de la tete, a eviter
    en production. Profiler la construction des labels si le debit de collecte
    devient limitant.
11. **Grille de bins fixe** : les offsets `-6..+6` couvrent des largeurs
    differentes selon `bin_step` ; les bins eloignes ont des labels presque
    toujours nuls. Le signal utile est concentre autour du bin actif.
12. **Domaine** : les labels sont construits sur les transitions de l'env
    (post-ATH, hard env synthetique). Les distributions de crash/volume en live
    peuvent differer ; ce n'est pas une garantie de PnL.

## 9. Notes d'integration

1. Les dependances existantes sont suffisantes : `model.py` importe
   `meteora_lp.predictive`, qui n'importe pas `model.py` (pas de cycle).
2. Ordre de merge recommande : `env.py` -> `model.py` -> `ppo.py` ->
   `scripts/train_general.py` -> tests.
3. Les modifications sont localisees et compatibles avec l'integration
   `features_v2` / `widths_v2` / `execution_model` de `integration_core` :
   aucun changement de dimension d'observation ni de tetes d'action.
4. `EnvConfig.predictive_head` est un flag declaratif ; `train()` le force a
   `True` si `TrainConfig.predictive_head=True` pour que le checkpoint soit
   autosuffisant.
5. `vec_env.py` n'est pas modifie : les nouveaux champs `info` sont des floats
   standards, transmis par la pipe existante. Le `reset` ne transmet pas le prix
   initial, d'ou le masque de la premiere decision.
6. Pour une evaluation : reconstruire le modele avec
   `ckpt["predictive_config"]` (ou laisser `None` pour ignorer la tete) ; le
   `load_state_dict` legacy filtre les cles predictives.

## 10. Repro

```bash
cd /tmp/opencode/lp_agents/integration_predictive

# Tests cibles
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_integration_predictive.py -q

# Suite complete
/home/legrandmonarqque/mg2/bin/python -m pytest -q

# Smoke CLI predictif
/home/legrandmonarqque/mg2/bin/python scripts/train_general.py \
    --dataset runs/general_dataset --iterations 2 --n-envs 2 --n-workers 1 \
    --epochs 1 --minibatch-envs 2 --d-model 32 --n-layers 1 --n-heads 4 \
    --ff-dim 64 --predictive-head --predictive-coef 0.1 \
    --predictive-horizons 1,3,12 --predictive-hidden 32 \
    --per-token-limit 4 --reward-clip 50 \
    --out runs_agent/predictive_cli_smoke
```

Resultat attendu : `34 passed` pour les tests cibles, `465 passed, 3 skipped,
420 subtests passed` pour la suite complete, et un `log.jsonl` contenant
`pred_loss`, `pred_volume_loss`, `pred_vol_loss`, `pred_fee_loss` et
`pred_crash_auc`.
