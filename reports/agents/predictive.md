# AGENT_REPORT - `predictive`

Tete auxiliaire de prevision pour la politique LP : volume futur, volatilite future,
fee yield futur par bin et probabilite de crash.

Statut : **livre et teste**. Aucun fichier coeur (`model.py`, `ppo.py`, `env.py`,
`hard_env.py`, etc.) n'a ete modifie.

## 0. Resume

Le modele actuel est causal et reactif : a la decision `t`, il ne voit que le passe.
Ce module ajoute une supervision auxiliaire qui n'entre pas dans l'action : elle
apprend a predire ce qui va se passer apres `t`, pour ensuite aider le policy a
choisir ou placer la liquidite et si les frais futurs valent le risque.

Trois briques sont livrees :

1. `meteora_lp/predictive.py` : labels, tete PyTorch, losses masquees, evaluation,
   scaler, checkpoints, adaptateur latent sans modification de `model.py`.
2. `scripts/train_predictive.py` : construit les labels depuis un dataset reel
   (`runs/selected_dataset`), entraine la tete sur les features ou sur le latent
   d'un transformer gele, sauvegarde un checkpoint.
3. `tests/test_predictive.py` : 32 tests (shapes, labels, causalite, losses,
   masquage, evaluation, overfit synthetique, checkpoint).

Resultat principal (tete sur features, mediane de 3 seeds, split test held-out) :

| Cible | Modele | Baseline constante | Gain MAE |
|---|---:|---:|---:|
| volume 5 min | MAE 2.55 % TVL, corr 0.58 | 3.68 % TVL | -30.6 % |
| volume 15 min | MAE 7.12 % TVL, corr 0.62 | 10.78 % TVL | -33.9 % |
| volume 60 min | MAE 27.64 % TVL, corr 0.68 | 42.08 % TVL | -34.3 % |
| volatilite 60 min | MAE 0.99 %, corr 0.72 | 1.76 % | -43.8 % |
| fee yield 60 min | MAE 47.4 bps, corr 0.53 | 52.3 bps | -9.3 % |
| crash 60 min | AUC 0.915, Brier 0.052 | AUC 0.500, Brier 0.072 | - |

## 1. Fichiers et perimetre

Fichiers crees :

- `meteora_lp/predictive.py`
- `scripts/train_predictive.py`
- `tests/test_predictive.py`
- `AGENT_REPORT.md`

Sorties (dans le workspace inscriptible) :

- `runs_agent/predictive/head.pt` : tete **features**, seed 0, meilleur checkpoint.
- `runs_agent/predictive/metrics.json`, `history.jsonl` : metriques et courbes.
- `runs_agent/predictive_train.out` : log complet du run principal.
- `runs_agent/predictive_seed1/`, `runs_agent/predictive_seed2/` : repetitions.
- `runs_agent/predictive_latent_h256/head.pt` : tete **latent** `d_model=384`,
  directement attachable a `runs/lp_v6_general_stage2/latest.pt`.
- `runs_agent/predictive_latent/` : ablation `hidden=128`.
- `runs_agent/predictive_latent_train.out`, `runs_agent/predictive_latent_h256.out`.

Aucun symlink `runs/`, `models/`, `vendor/` n'a ete modifie.

## 2. Labels

### 2.1 Alignement causal

Une bougie = 5 minutes. Pour une decision a l'indice `t` :

- features : bougies `<= t` uniquement ;
- cibles : bougies `t+1 .. t+h` ;
- les `h` dernieres lignes n'ont pas de futur : labels `NaN`, ignores par la loss.

Cette regle est testee explicitement : modifier les bougies apres `t` ne change pas
les features jusqu'a `t` (`FeatureTests.test_features_are_causal`), et les labels
de volume/volatilite sont verifies par rapport aux sommes manuelles.

### 2.2 Volume futur (5 / 15 / 60 min)

Avec `v_i` le volume de la bougie `i` en SOL et `TVL` la TVL du pool en SOL :

```text
V_{t,h} = sum_{i=t+1}^{t+h} v_i
y^V_{t,h} = log1p( 100 * V_{t,h} / TVL )
```

Horizons par defaut : `h in {1, 3, 12}` decisions, soit 5, 15 et 60 minutes.
La cible est donc le volume futur en **pourcentage de TVL** (espace log1p).

### 2.3 Volatilite future

Avec `c_i` le close et `r_i = log(c_i / c_{i-1})` :

```text
sigma_{t,h} = sqrt( sum_{i=t+1}^{t+h} r_i^2 )
y^sigma_{t,h} = log1p( 100 * sigma_{t,h} )
```

C'est la volatilite realisee sur l'horizon, en pourcentage, pas une annualisation.
Horizons par defaut : 5, 15 et 60 minutes.

### 2.4 Fee yield futur par bin

La grille par defaut est `fee_offsets = (-6, ..., +6)`, relative au bin actif a la
decision `t`. Pour chaque bougie future `i`, on estime la plage de bins traversee :

```text
step = log1p(bin_step / 1e4)
b_low(i)  = floor( log(low_i / close_t) / step )
b_high(i) = ceil(  log(high_i / close_t) / step )
```

Si `high/low` ne sont pas fournis, la plage est le segment
`close_{i-1} -> close_i`. Le volume de la bougie est reparti uniformement sur les
bins traverses. Pour un offset `k` de la grille :

```text
overlap(i,k) = max(0, min(b_high(i), k) - max(b_low(i), k) + 1)
               / (b_high(i) - b_low(i) + 1)

share_{t,k} = sum_i v_i * overlap(i,k) / sum_i v_i

fee_yield_{t,k} = 1e4 * fee_rate * share_{t,k} / liquidity_share_k

y^F_{t,k} = log1p( clip(fee_yield_{t,k}, 0, 10000) )
```

`liquidity_share_k` vaut `1/n_bins` (liquidite uniforme) par defaut, ou la part
normalisee passee via `liquidity=[...]`. La cible est en **points de base (bps) de
rendement sur la liquidite du bin** sur l'horizon de 60 minutes.

Interpretation : c'est une mesure de **ou passe le volume** et de l'opportunite de
frais par bin, pas un PnL net (pas d'IL, pas de cout d'entree, pas de MEV).
Si un dataset de frais par bin est disponible, il faut le preferer ; voir la
section 9.5.

### 2.5 Probabilite de crash

Par defaut, horizon 60 minutes (`crash_horizon=12`) et drawdown 5 %
(`crash_drawdown=0.05`) :

```text
crash_{t} = 1{ min_{i=t+1..t+h} low_i / close_t <= 1 - 0.05 }
```

Si `low` n'est pas disponible, on utilise `close`. C'est un label de **drawdown
realise** (mèche incluse), pas une probabilite de liquidation executable.

### 2.6 Transformations, NaN et masques

- Volume, volatilite et fee yield sont transformes en `log1p` puis standardises
  par colonne avec les statistiques du **train uniquement** (`TargetScaler`).
- Toute cible dont une entree necessaire est `NaN` (prix, volume, future
  indisponible, volume total nul) reste `NaN`.
- Les losses ignorent automatiquement les `NaN`, et acceptent en plus :
  - `PredictiveMasks.valid` de shape `[B, L]` (padding, positions futures non connues) ;
  - des masques par famille de la shape de la cible.

## 3. Module PyTorch

### 3.1 `PredictiveHead`

```python
PredictiveHead(input_dim, config, extra_dim=0)
```

- Entree : `[B, L, input_dim]` (features brutes ou latent du transformer).
- `extra_dim > 0` : concatene des features connues (`[B, L, extra_dim]`) avant le
  tronc (par exemple fee rate, bin step, capital).
- Tronc partage : LayerNorm -> Linear(GELU) -> Dropout -> Linear(GELU).
- Quatre tetes lineaires :
  - `volume` : `[B, L, len(volume_horizons)]`
  - `volatility` : `[B, L, len(volatility_horizons)]`
  - `fee_yield` : `[B, L, len(fee_offsets)]`
  - `crash_logit` : `[B, L]`, `crash_prob = sigmoid(crash_logit)`
- Les entrees non finies sont remplacees par 0 (`nan_to_num`) : les sorties sont
  toujours finies, meme si une feature est `NaN`.

Parametres : 23 770 pour `input_dim=35`, `hidden=128`, 3+3+13 cibles ;
170 260 pour `input_dim=384`, `hidden=256`.

### 3.2 Adaptateur latent et module

`TransformerLatentAdapter(model)` reproduit la passe avant de `LPTransformer`
jusqu'a `norm` :

```text
hidden = in_proj(seq) + pos[:, :L]
hidden = encoder(hidden, mask=causal_mask[:L, :L], is_causal=True)
latent = norm(hidden)
```

- Le transformer est **gele** par defaut (`freeze=True`) : parametres
  `requires_grad=False`, mode `eval`, et il n'est pas enregistre dans le
  `state_dict` de l'adaptateur (pas de duplication de 7 M de parametres).
- `PredictiveModule(model, config, extra_dim=..., freeze=True)` combine
  l'adaptateur et la tete. `forward(seq)` retourne `PredictiveOutputs`.
- `attach_predictive_head(model, checkpoint_path, ...)` charge un checkpoint
  latent et l'attache a un `LPTransformer` existant. Le scaler et les metadonnees
  sont copies sur `module.scaler` et `module.checkpoint_metadata`.

### 3.3 Checkpoints

`save_predictive_checkpoint` / `load_predictive_checkpoint` sauvegardent :

- `state_dict` de la tete ;
- `config` (`PredictiveConfig` serialisee en JSON) ;
- `input_dim`, `extra_dim` ;
- `scaler` (moyennes/ecarts-types par colonne) ;
- `metadata_json` (dataset, metriques, historique, etc.) ;
- `feature_names`.

Le chargement utilise `torch.load(weights_only=True)` ; le checkpoint ne contient
que des tenseurs, scalaires, listes et chaines.

## 4. Losses

Pour chaque famille, la cible peut etre manquante. On definit le masque
`M = isfinite(target) & mask_famille & valid` et :

```text
L_huber(pred, target; M) =
    mean_{M} smooth_l1(pred, target, beta=huber_delta)   si M non vide
    0                                                     sinon

L_bce(logit, target; M) =
    mean_{M} BCEWithLogits(logit, clamp(target, 0, 1))  si M non vide
    0                                                    sinon

L = w_V * L_huber(volume)
  + w_sigma * L_huber(volatilite)
  + w_F * L_huber(fee_yield)
  + w_C * L_bce(crash)
```

Defauts : `huber_delta=1`, poids `1.0 / 0.5 / 0.5 / 0.2`. Une famille entierement
masquee contribue exactement 0, sans `NaN` ni gradient faux : le graphe reste
valide (`prediction.sum() * 0`).

`smooth_l1_loss` est la Huber de PyTorch (`beta=delta`) : quadratique pres de 0,
lineaire au-dela, robuste aux queues lourdes des labels de volume/frais.

## 5. Evaluation

`evaluate_predictions(outputs, targets, config=..., masks=...)` calcule, en
ignorant les `NaN` :

- `volume_mae_{5,15,60}m`, `volume_corr_{...}` (Pearson) ;
- `volatility_mae_{...}`, `volatility_corr_{...}` ;
- `fee_yield_mae`, `fee_yield_corr` (toutes positions/bins),
  `fee_yield_corr_positive` (uniquement les cibles > 0),
  `fee_yield_corr_bin_k` par offset et moyenne des correlations par bin ;
- `crash_auc` (Mann-Whitney avec rangs moyens pour les ex aequo),
  `crash_brier`, `crash_base_rate`, `crash_n` ;
- les comptes `*_n`.

Les sorties et cibles doivent etre dans le meme espace. Le script les
denormalise d'abord (`expm1`) pour exprimer les MAE en unites physiques :
% de TVL, % de volatilite, bps de fee yield.

## 6. Dataset et entrainement

### 6.1 Dataset reel

`runs/selected_dataset` (Meteora DLMM, bougies 5 min post-ATH, 30 jours max) :

- 119 entrees dans le manifest, 115 fichiers token exploitables ;
- splits : 66 train, 15 validation, 34 test (les 4 erreurs du manifest sont ignorees) ;
- 462 816 bougies train, 89 925 validation, 218 710 test ;
- volumes en USD dans les bougies, convertis en SOL avec `--sol-price 71.9`
  (meme convention que `hard_env.py`).

### 6.2 Script

```bash
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --epochs 30 --batch-size 16 --patience 10 --test-splits test
```

Mode features (defaut) : `input_dim=35`, `hidden=128`.

Mode latent (tete sur le latent d'un transformer gele) :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --mode latent \
    --transformer-checkpoint runs/lp_v6_general_stage2/latest.pt \
    --epochs 50 --batch-size 16 --hidden 256 --lr 5e-4 \
    --patience 12 --test-splits test \
    --out-dir runs_agent/predictive_latent_h256
```

Le script :

1. lit le manifest et prepare chaque token (features + labels) ;
2. fit le `TargetScaler` sur le train uniquement ;
3. decoupe en fenetres `seq_len=288`, `stride=288` ;
4. entraine la tete avec AdamW, gradient clipping a 1.0 ;
5. evalue la loss et les metriques physiques sur la validation ;
6. garde le meilleur checkpoint (early stopping) ;
7. evalue optionnellement le split test avec le meilleur checkpoint ;
8. ecrit `head.pt`, `metrics.json`, `history.jsonl`.

Smoke test rapide :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --epochs 2 --max-tokens 6 --limit-bars 1200 --seq-len 200 \
    --stride 200 --batch-size 4 --max-windows 60 --hidden 64 --device cpu
```

### 6.3 Hyperparametres du run principal

| Parametre | Valeur |
|---|---|
| features | 35 (`env.N_FEATURES`) |
| cibles | volume 3, volatilite 3, fee 13, crash 1 |
| hidden / dropout | 128 / 0.0 |
| seq_len / stride | 288 / 288 |
| batch | 16 |
| epochs / patience | 30 / 10 |
| lr / weight decay | 1e-3 / 1e-4 |
| huber delta | 1.0 |
| poids volume/vol/fee/crash | 1.0 / 0.5 / 0.5 / 0.2 |
| early stop | epoch 23, meilleur epoch 13 |
| duree | 23.8 s sur RX 7900 XT |
| parametres tete | 23 770 |

Le run latent h256 : 50 epochs (meilleur 44), 82 s, 7.23 M parametres de
transformer gele + 170 260 parametres de tete.

## 7. Resultats

### 7.1 Tete features (mediane de 3 seeds)

Baseline = prediction constante (moyenne du train dans l'espace transforme),
denormalisee dans le meme espace physique. Les seeds varient l'initialisation et
l'ordre des batchs ; les splits sont identiques.

Validation (15 tokens, 306 fenetres) :

| Metrique | Modele (mediane) | Baseline | Gain |
|---|---:|---:|---:|
| volume MAE 5 min (% TVL) | 2.121 | 3.193 | -33.6 % |
| volume MAE 15 min | 5.788 | 9.413 | -38.5 % |
| volume MAE 60 min | 21.922 | 37.290 | -41.2 % |
| volume corr 5 / 15 / 60 min | 0.691 / 0.719 / 0.753 | - | - |
| volatilite MAE 5 min (%) | 0.316 | 0.406 | -22.1 % |
| volatilite MAE 15 min | 0.526 | 0.816 | -35.6 % |
| volatilite MAE 60 min | 0.933 | 1.785 | -47.7 % |
| volatilite corr 5 / 15 / 60 min | 0.436 / 0.569 / 0.696 | - | - |
| fee yield MAE (bps) | 58.696 | 63.641 | -7.8 % |
| fee yield corr | 0.529 | 0.310 | - |
| fee yield corr (cibles > 0) | 0.548 | 0.252 | - |
| crash AUC | 0.861 | 0.500 | - |
| crash Brier | 0.061 | 0.071 | - |

Test held-out (34 tokens, 756 fenetres) :

| Metrique | Modele (mediane) | Baseline | Gain |
|---|---:|---:|---:|
| volume MAE 5 min (% TVL) | 2.551 | 3.677 | -30.6 % |
| volume MAE 15 min | 7.124 | 10.784 | -33.9 % |
| volume MAE 60 min | 27.640 | 42.081 | -34.3 % |
| volume corr 5 / 15 / 60 min | 0.582 / 0.615 / 0.679 | - | - |
| volatilite MAE 5 min (%) | 0.341 | 0.420 | -18.7 % |
| volatilite MAE 15 min | 0.570 | 0.833 | -31.5 % |
| volatilite MAE 60 min | 0.987 | 1.755 | -43.8 % |
| volatilite corr 5 / 15 / 60 min | 0.495 / 0.622 / 0.718 | - | - |
| fee yield MAE (bps) | 47.391 | 52.261 | -9.3 % |
| fee yield corr | 0.531 | 0.286 | - |
| fee yield corr (cibles > 0) | 0.552 | 0.227 | - |
| crash AUC | 0.915 | 0.500 | - |
| crash Brier | 0.052 | 0.072 | - |

Dispersion entre seeds tres faible : volume corr test 0.529-0.593,
crash AUC 0.914-0.915, fee corr 0.518-0.531. Les resultats ne dependent donc pas
d'une initialisation chanceuse.

### 7.2 Tete latent (attachable au transformer existant)

Checkpoint : `runs_agent/predictive_latent_h256/head.pt`, latent de
`runs/lp_v6_general_stage2/latest.pt` (`d_model=384`), seed 0.

| Metrique | Validation | Test |
|---|---:|---:|
| volume MAE 5 / 15 / 60 min | 2.304 / 6.116 / 21.297 | 3.022 / 8.108 / 28.350 |
| volume corr 5 / 15 / 60 min | 0.616 / 0.672 / 0.753 | 0.493 / 0.548 / 0.646 |
| volatilite MAE 5 / 15 / 60 min | 0.336 / 0.579 / 1.067 | 0.370 / 0.650 / 1.202 |
| volatilite corr 5 / 15 / 60 min | 0.378 / 0.515 / 0.650 | 0.418 / 0.547 / 0.645 |
| fee yield MAE (bps) | 59.566 | 48.305 |
| fee yield corr | 0.495 | 0.500 |
| crash AUC | 0.847 | 0.892 |
| crash Brier | 0.062 | 0.056 |

La tete latent reste nettement au-dessus de la baseline et est directement
utilisable sur le policy existant. Elle est legerement moins bonne que la tete
features : le latent du policy est optimise pour le PnL, pas pour la prevision.
C'est un point d'integration important (section 9).

### 7.3 Lecture

- **Volume et volatilite** : signal robuste, stable entre seeds, meilleur a 60 min
  (les agregats sont moins bruites).
- **Crash** : AUC 0.86-0.92, Brier 0.05-0.06 contre 0.07 pour la base rate. Le
  label etant un drawdown intra-bougie, une partie du signal vient de la
  volatilite et du regime, pas d'une horloge magique.
- **Fee yield** : amelioration MAE modeste (-8 a -9 %), mais correlation environ
  doublee (0.53 vs 0.29). Le gain est surtout sur le **classement des opportunites**
  (bin 0 corr 0.61-0.65 ; bins lointains proches de 0 car les cibles y sont
  majoritairement nulles). C'est suffisant pour un signal d'aide au choix de
  largeur, pas pour remplacer le PnL.
- **Tete latent** : utilisable directement, mais la tete features est meilleure
  pour la prevision. Une piste est de concatener latent + features de marche
  (`extra_dim`) ou d'ajouter un adaptateur entraine.

## 8. Tests

Commande :

```bash
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_predictive.py -q
```

Resultat : **32 passed** en ~3 s.

Couverture :

- shapes des labels et des sorties de tete ;
- alignement volume et volatilite par rapport a un calcul manuel ;
- label crash sur une chute connue ;
- localisation du fee yield sur les bons offsets et effet de `liquidity` ;
- propagation des NaN et des futurs indisponibles ;
- features causales (modifier le futur ne change pas le passe) ;
- one-hot d'action compatible avec l'etat initial de `env` ;
- Huber/BCE masquees : modifier une cible hors masque ne change pas la loss,
  famille entierement manquante -> loss 0 et gradients finis ;
- shapes/validation de la tete, `extra_dim`, entrees NaN -> sorties finies ;
- adaptateur latent (gel, shapes, longueur max) ;
- `attach_predictive_head` et erreur explicite si `input_dim != d_model` ;
- scaler round-trip vers les unites physiques ;
- checkpoint save/load et egalite des sorties ;
- evaluation MAE/corr/AUC/Brier, AUC connue, masques ;
- overfit d'un lot synthetique : loss divisee par > 2.2 et correlation volume
  > 0.9 apres 300 pas.

Suite complete du projet : **87 passed, 415 subtests** (aucune regression).

## 9. Integration dans `model.py` et `ppo.py` (sans modification)

### 9.1 Principe

La tete n'est **pas** necessaire pour l'action. Deux modes d'utilisation :

- **Phase A (recommandee, sans retraining)** : calculer les previsions a chaque
  decision et les utiliser comme signal de gating/monitoring (crash, volume,
  fee yield). Aucune modification de `model.py`/`ppo.py` n'est necessaire.
- **Phase B** : ajouter une loss auxiliaire dans `ppo_update`, calculee sur le
  latent du transformer et des labels construits depuis les rollouts. Cela aide
  le latent a conserver l'information de marche, sans changer l'espace d'action.
- **Phase C (plus invasive)** : injecter les previsions dans l'observation ou
  conditionner la politique dessus. Necessite de changer `N_FEATURES` et de
  reentrainer ; a ne faire qu'apres A/B.

### 9.2 Attacher une tete latent au transformer existant

Exemple avec le checkpoint latent `d_model=384` :

```python
import torch
from meteora_lp.env import N_FEATURES
from meteora_lp.model import LPTransformer
from meteora_lp.predictive import attach_predictive_head

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load("runs/lp_v6_general_stage2/latest.pt", map_location=device, weights_only=False)
train = ckpt["train"]
model = LPTransformer(
    N_FEATURES,
    max_len=289,
    d_model=train["d_model"],
    n_heads=train["n_heads"],
    n_layers=train["n_layers"],
    ff_dim=train["ff_dim"],
).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

aux = attach_predictive_head(
    model,
    "runs_agent/predictive_latent_h256/head.pt",
    map_location=device,
).to(device).eval()

seq = ...  # [B, L, N_FEATURES], exactement l'entree de LPTransformer.forward
with torch.no_grad():
    forecasts = aux(seq)                    # sorties normalisees
    physical = aux.scaler.denormalize_outputs(forecasts)

volume_pct_tvl = physical.volume            # [B, L, 3] -> 5, 15, 60 min
volatility_pct = physical.volatility        # [B, L, 3]
fee_yield_bps = physical.fee_yield          # [B, L, 13] offsets -6..+6
crash_prob = physical.crash_prob()          # [B, L]
```

Points importants :

- `aux.scaler` est rempli par `attach_predictive_head`. Sans lui, les sorties
  restent dans l'espace standardise.
- `aux.checkpoint_metadata` contient les metriques du checkpoint.
- Le `state_dict` de `aux` ne contient que la tete ; le transformer n'est pas
  duplique.
- `seq` doit avoir `L <= max_len` (289 pour le checkpoint v6). Le module leve une
  erreur explicite sinon.
- La tete **features** (`runs_agent/predictive/head.pt`, `input_dim=35`) ne peut
  pas etre attachee a un latent `d_model=384` : `attach_predictive_head` leve une
  erreur. Utiliser le checkpoint latent pour ce mode.

### 9.3 Utiliser la tete features en standalone

Pour un screening offline ou un service de prevision separe, sans transformer :

```python
import torch
from meteora_lp.predictive import (
    build_features_from_bars,
    load_predictive_checkpoint,
)

head_ckpt = load_predictive_checkpoint("runs_agent/predictive/head.pt")
features = build_features_from_bars(
    bars,
    bin_step=bin_step,
    fee_rate=fee_rate,
    tvl_sol=tvl_sol,
)
with torch.no_grad():
    outputs = head_ckpt.head(torch.from_numpy(features).unsqueeze(0))
physical = head_ckpt.scaler.denormalize_outputs(outputs)
```

Cette voie est celle des resultats de la section 7.1. Dans le vrai env, les
features de position (`in_range`, `has_position`, `dist_low`, ...) existent, mais
le builder offline les met a zero (pas de position) ; c'est une limite pour le
transfert direct.

### 9.4 Phase B : loss auxiliaire dans `ppo_update`

`LPTransformer.forward` ne retourne pas le latent. On peut le capturer sans
toucher `model.py` avec un forward hook sur `model.norm` :

```python
captured: dict[str, torch.Tensor] = {}
handle = model.norm.register_forward_hook(
    lambda module, inputs, output: captured.__setitem__("latent", output)
)
try:
    logits, values = model(feats[idx])
    latent = captured["latent"]           # [B, horizon+1, d_model]
finally:
    handle.remove()

latent = latent[:, :horizon].detach()      # gele pour les premieres experiences
aux_outputs = aux_head(latent)
aux_losses = predictive_loss(
    aux_outputs,
    aux_targets[idx][:, :horizon],
    config=aux_cfg,
    valid=aux_valid[idx][:, :horizon],
)
loss = (
    policy_loss
    + cfg.vf_coef * value_loss
    - cfg.ent_coef * entropy.mean()
    + cfg.aux_coef * aux_losses["loss"]
)
```

Recommandations :

- `aux_coef` faible (0.05-0.2) au debut ; monitorer `approx_kl`, l'entropie et le
  PnL. Une loss auxiliaire trop forte peut detourner le latent de la politique.
- Optimiseur separe pour `aux_head` (lr 1e-3) ou lr reduit dans l'optimiseur PPO ;
  le transformer peut rester gele (`latent.detach()`).
- Le hook renvoie exactement le meme latent que
  `TransformerLatentAdapter` ; il n'y a pas de divergence de calcul.
- Initialiser `aux_head` depuis `runs_agent/predictive_latent_h256/head.pt`
  (warm start) puis affiner sur les rollouts de l'env cible : cela reduit le
  covariate shift entre les bougies du dataset et l'env de PPO.

### 9.5 Construire les labels dans `collect_rollouts`

L'alignement doit etre strict. Dans `collect_rollouts` (ppo.py), a l'iteration
`t`, `feats[:, t]` est l'observation **avant** l'action, `infos` decrit
l'intervalle `(t, t+1]`. Le futur d'une position `t` est donc :

```text
volume_futur[t, j]  = sum_{i=t}^{t+h_j-1} volume_interval[i]
ret[i]             = log(price[i+1] / price[i])
vol_futur[t, j]    = sqrt( sum_{i=t+1}^{t+h_j} ret[i]^2 )
crash[t]           = 1{ min_{i=t+1..t+h} low[i] / price[t] <= 1 - 0.05 }
```

Pseudo-code a ajouter dans `collect_rollouts` :

```python
n = len(seeds)
interval_volume = np.zeros((n, horizon), dtype=np.float32)
interval_fee = np.zeros((n, horizon), dtype=np.float32)
prices = np.zeros((n, horizon + 1), dtype=np.float32)
prices[:, 0] = initial_price
for t in range(horizon):
    ...
    next_feats, step_rewards, infos = vec.step(acts_np)
    interval_volume[:, t] = [info["volume_sol"] for info in infos]
    interval_fee[:, t] = [info["fees_interval_sol"] for info in infos]
    prices[:, t + 1] = [info["price"] for info in infos]
```

Champs d'info disponibles aujourd'hui : `volume_sol`, `swaps`,
`fees_interval_sol`, `fee_total_sol`, `active_id`, `fee_rate`, `ext_dev`,
`D`, `executed`, `token`, `chute`. Il manque `price`, `tvl_sol` et le pas de bin
pour construire les labels de volatilite/crash et normaliser le volume. Patch
d'instrumentation recommande (non applique, `env.py` hors perimetre) :

```python
# dans LPEnv._measure, a la fin de la construction de last_info
self.last_info["price"] = p_ext
self.last_info["pool_price"] = p_pool
self.last_info["bin_step"] = self.params.bin_step
self.last_info["tvl_sol"] = self.tvl_sol
```

Pour le fee yield **par bin**, il faut les deltas de frais par bin. `LbPool`
expose deja `Bin.fee_x_per_share` et `Bin.fee_y_per_share` (Q64.64). On peut
snapshotter ces valeurs pour les bins de la grille avant/apres chaque intervalle
et convertir les deltas en frais via la liquidite du bin :

```text
delta_fee_x_bin = (fee_x_per_share_apres - fee_x_per_share_avant) * supply >> 64
```

A defaut, utiliser le proxy du script (part du volume futur par bin) et le
documenter comme tel. Ne pas presenter le proxy comme un fee yield comptable
exact.

### 9.6 Gating / conditioning des actions

Gating simple, sans changer l'architecture :

```python
physical = aux.scaler.denormalize_outputs(aux(seq))
crash = physical.crash_prob()[:, -1]              # [B]
vol60 = physical.volatility[:, -1, 2]              # [B]
fee0 = physical.fee_yield[:, -1, center_index]     # [B], offset 0
edge_bps = fee0 - entry_cost_bps - crash * il_penalty_bps(vol60)
allow_reposition = (crash < 0.35) & (edge_bps > 0)
```

On peut ensuite :

- masquer `reposition` dans `sample_actions` quand `allow_reposition` est faux ;
- biaiser le logit `reposition` par `alpha * (edge_bps - seuil) / echelle` ;
- choisir la largeur parmi `WIDTH_PCTS` en maximisant le fee yield predit sur les
  bins couverts, sous contrainte de crash.

Ces regles sont des **priors d'inference** : elles doivent etre A/B testees sur
validation (seuils 0.2-0.5 pour le crash), pas ajoutees au PPO sans evaluation.

Conditioning (phase C) : pour que la politique utilise les previsions de facon
apprise, il faut ajouter des features (par exemple 7 valeurs : volume 5/15/60,
vol 5/15/60, crash) a `seq`. Cela impose de passer `N_FEATURES` de 35 a 42,
d'adapter `FEATURE_NAMES`, `LPTransformer.n_features` et tous les checkpoints,
puis de reentrainer. Alternative moins invasive : un adaptateur FiLM qui prend
les previsions et module le latent, sans changer `N_FEATURES`.

### 9.7 Patch optionnel de `model.py`

Si les hooks de forward ne sont pas souhaites, la modification minimale est :

```python
def forward(self, seq, return_hidden: bool = False):
    ...
    value = self.value(hidden).squeeze(-1)
    if return_hidden:
        return logits, value, hidden
    return logits, value
```

Ce patch n'est **pas applique** (consigne : ne pas modifier le coeur). Il casse
les appelants existants seulement s'ils passent `return_hidden=True` ; le defaut
est compatible. La variante hook ne demande aucune modification et produit le
meme tenseur.

### 9.8 Checklist d'integration

1. Verifier `input_dim` du checkpoint vs `d_model` (ou `N_FEATURES`).
2. Charger le scaler avec le checkpoint ; sans lui, les sorties sont normalisees.
3. Garder le transformer en `eval()` et gele pour la phase A/B.
4. Aligner les labels sur `feats[t]` (futur = `t+1 .. t+h`, pas `t`).
5. Masquer les `h` dernieres positions de chaque episode (`valid` ou `NaN`).
6. Utiliser un optimiseur separe pour la tete ; `aux_coef` petit.
7. Evaluer sur les seeds et le split test avec les memes checkpoints de politique.
8. Comparer : sans aux, avec aux loss, avec gating, avec les deux.
9. Verifier que le crash gating ne detruit pas les frais (drawdown vs fee income).
10. Ne jamais utiliser un label futur comme entree de la politique a `t`.

## 10. Limites

1. **Fee yield par bin approxime** : les bougies OHLCV ne donnent pas les frais
   par bin. Le label repose sur la part de volume traversant chaque offset, avec
   une liquidite uniforme (ou fournie). Les vrais frais par bin exigent
   `fee_x_per_share`/`fee_y_per_share` ou un dataset `bin_state_5m`.
2. **Pas d'IL ni de couts d'entree** dans les labels : le fee yield est brut.
   Le policy doit comparer ce signal au cout d'entree (agent execution) et au
   risque d'IL, pas l'utiliser seul.
3. **Features offline** : `build_features_from_bars` met les champs de position a
   zero. Pour le mode features en production, il faut brancher
   `build_features_from_bars` sur les vrais features de l'env ou entrainer sur le
   latent.
4. **Split par token, pas temporel** : les fenetres ne se recouvrent pas dans un
   token (stride = seq_len), mais il n'y a pas de validation walk-forward. Les
   resultats test sont sur des tokens jamais vus, pas sur une periode future.
5. **Domaine post-ATH** : le dataset est constitue de fenetres post-ATH de tokens
   selectionnes. La base rate de crash (5.4 % train, 7.7 % val/test) est propre a
   ce regime ; en live, la distribution peut differer.
6. **Scaler global** : un seul jeu de moyennes/ecarts-types pour tous les tokens.
   Les features `bin_step` et `tvl` aident, mais une calibration par token ou un
   embedding de pool pourrait ameliorer le fee yield.
7. **Bins lointains** : les correlations par bin au-dela de +/-2 sont proches de
   0 car les cibles y sont presque toujours nulles. Le signal utile est concentre
   autour du bin actif.
8. **Crash non calibre** : l'AUC est bonne mais le Brier reste a 0.05-0.06. Une
   calibration (temperature scaling/isotonic) est recommandee avant d'utiliser
   une probabilite comme seuil de risque.
9. **Pas de garantie de PnL** : ce module predit des variables de marche. Il ne
   prouve pas que le policy gagne de l'argent ; l'A/B sur PnL/drawdown reste
   necessaire.
10. **Grille de bins fixe** : les offsets `-6..+6` couvrent des plages de prix
    differentes selon `bin_step` (0.2 % a 1 %). La tete voit `bin_step` mais une
    grille normalisee par la largeur de position serait plus comparable entre
    pools.
11. **Tete fee independante par bin** : les 13 sorties sont des regressions
    independantes. Une tete softmax sur la **part de volume** par bin (somme = 1)
    serait plus adaptee a la question "ou va passer le volume", puis le fee yield
    serait derive de la part et de la liquidite.
12. **Une seule architecture de tete** : MLP partage. Un modele sequence
    (causal) sur les previsions ou un mixture-of-experts par regime pourrait
    faire mieux, au prix de la complexite.

## 11. Repro

```bash
# Tests
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_predictive.py -q
/home/legrandmonarqque/mg2/bin/python -m pytest -q

# Run principal features (checkpoint livre)
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --epochs 30 --batch-size 16 --patience 10 --test-splits test

# Seeds supplementaires
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --epochs 30 --batch-size 16 --patience 10 --test-splits test \
    --seed 1 --out-dir runs_agent/predictive_seed1
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --epochs 30 --batch-size 16 --patience 10 --test-splits test \
    --seed 2 --out-dir runs_agent/predictive_seed2

# Run latent direct-attachable
/home/legrandmonarqque/mg2/bin/python scripts/train_predictive.py \
    --mode latent --transformer-checkpoint runs/lp_v6_general_stage2/latest.pt \
    --epochs 50 --batch-size 16 --hidden 256 --lr 5e-4 --patience 12 \
    --test-splits test --out-dir runs_agent/predictive_latent_h256
```

Fichiers de resultats :

- `runs_agent/predictive/metrics.json` (run principal, seed 0) ;
- `runs_agent/predictive_seed1/metrics.json`, `..._seed2/metrics.json` ;
- `runs_agent/predictive_latent_h256/metrics.json` ;
- `runs_agent/predictive_train.out`, `runs_agent/predictive_latent_h256.out`.

## 12. Conclusion

La brique predictive est prete pour une integration progressive :

- **maintenant** : gating/monitoring avec la tete latent ou features, sans
  toucher au coeur, pour mesurer l'effet sur le drawdown et les frais ;
- **ensuite** : loss auxiliaire dans PPO via le hook `model.norm`, avec les labels
  construits depuis les rollouts et un `aux_coef` faible ;
- **plus tard** : conditioning appris des previsions dans l'observation, apres
  A/B concluant et avec un reentrainement complet.

Les preuves actuelles sont des metriques de prevision (MAE, correlation, AUC),
pas des performances de trading. Le volume, la volatilite et le crash sont des
signaux nets ; le fee yield par bin est un signal de classement utile mais
approximatif, a confronter aux couts et a l'IL avant toute decision de taille.
