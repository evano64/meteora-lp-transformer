# Rapport agent `features`

## 1. Resume

Objectif : ajouter les features manquantes du projet (momentum signe, drawdown, TVL,
turnover, fee yield, concentration des bins, cout d'entree, regime, PnL cumule,
distance a la bin active, inventaire token/SOL) dans un module **independant**,
testable, sans modifier `meteora_lp/env.py` ni le modele actuel.

Livre :

- `meteora_lp/features_v2.py` : extracteur incremental, 46 features nommees,
  vectorisation, normalisation, adaptateurs `LbPool` / `Position`.
- `scripts/features_v2_preview.py` : apercu sur un pool reel de
  `runs/selected_dataset`.
- `tests/test_features_v2.py` : 34 tests unitaires.
- `runs_agent/features_v2_preview.txt` et `.csv` : sorties de l'apercu.

Aucun fichier coeur (`env.py`, `model.py`, `ppo.py`, datasets, `runs/`, `models/`,
`vendor/`) n'a ete modifie.

## 2. API

### Classe principale

```python
from meteora_lp.features_v2 import FeatureExtractorV2, MarketState, PoolState, PositionState

extractor = FeatureExtractorV2(default_capital_sol=10.0)
extractor.reset()  # entre deux episodes

features = extractor.update(
    MarketState(
        price=0.00002,          # SOL par token humain (ou unite de cotation)
        volume_sol=12.5,        # volume de la bougie
        tvl_sol=1000.0,
        fee_rate=0.01,          # fraction : 0.01 = 1 %
        bin_step=100,
        active_bin=-42,
        bins={-45: 3.0, -44: 4.0},  # liquidite valorisee
        high=0.000021,
        timestamp=1_700_000_000,
    ),
    pool=PoolState(...),        # optionnel si tout est dans MarketState
    position=PositionState(...) # optionnel : position + wallet + PnL
)
features["ret_12"]       # acces par nom
features.as_dict()       # dict nom -> float
features.values          # np.ndarray (46,)
```

`update` accepte aussi :

- un mapping pour `market`, `pool`, `position` ;
- un prix scalaire pour `market` ;
- un `LbPool` et un `Position` du projet (duck-typing) ; les montants et frais
  sont alors lus via `amounts()` / `peek_pending_fees()`.

Surcharges disponibles pour l'integration dans `env.py` :
`wallet_token`, `wallet_sol`, `equity_sol`, `capital_sol`, `pnl_sol`, `pnl_pct`,
`opened_bars`, `entry_cost_sol`.

### Fonctions

| Fonction | Role |
|---|---|
| `vectorize(features, names=FEATURE_NAMES_V2)` | dict / `FeatureVector` / sequence -> `np.ndarray` ordonne, fini |
| `fit_normalization(samples)` | mediane + IQR (fallback ecart-type), plancher d'echelle |
| `normalize_features(features, stats=None)` | `clip((x - center) / scale)` |
| `default_normalization()` | normalisation par defaut sans ajustement |
| `normalization_to_dict` / `normalization_from_dict` | sauvegarde JSON des stats |
| `estimate_entry_cost_sol(width, ...)` | cout d'ouverture estime (tx + loyers) |

Constantes : `FEATURE_NAMES_V2`, `N_FEATURES_V2` (= 46), `FEATURE_GROUPS`,
`DEFAULT_NORMALIZATION`, `RETURN_LAGS`.

## 3. Liste des features et formules

Conventions :

- `P_t` = prix de la bougie `t` ; `r_t = ln(P_t / P_{t-1})`.
- `V_t` = volume de la bougie en unite de cotation ; `TVL_t` = TVL.
- `fee_rate` = taux de frais en fraction (`0.01` = 1 %).
- `active` = bin active ; `[lower, upper]` = range de la position ; `W` = largeur.
- Les valeurs manquantes / NaN / infinies sont remplacees par une valeur neutre ;
  aucune feature retournee n'est NaN ou infinie.

### 3.1 Momentum (5)

| Feature | Formule | Commentaire |
|---|---|---|
| `ret_1` | `ln(P_t / P_{t-1})` | rendement signe 1 bougie |
| `ret_3` | `ln(P_t / P_{t-3})` | rendement signe 3 bougies |
| `ret_12` | `ln(P_t / P_{t-12})` | 1 heure a 5 min |
| `ret_48` | `ln(P_t / P_{t-48})` | 4 heures a 5 min |
| `ret_accel` | `ret_1 - ret_3 / 3` | acceleration / retournement court terme |

Pendant le warm-up (historique insuffisant), le rendement vaut `0.0`.

### 3.2 Drawdown prix (1)

| Feature | Formule |
|---|---|
| `drawdown_recent` | `P_t / max(H_{t-W+1..t}) - 1`, `W = 288` par defaut |

`H` est le plus haut de bougie (`MarketState.high`, sinon `price`). La valeur est
dans `[-1, 0]` ; `0` signifie que le prix est au plus haut de la fenetre.

### 3.3 Volatilite EWMA (3)

| Feature | Formule |
|---|---|
| `vol_fast` | `sqrt(var_fast)` |
| `vol_slow` | `sqrt(var_slow)` |
| `vol_ratio` | `vol_fast / vol_slow` (0 si `vol_slow = 0`) |

Mise a jour EWMA avec poids d'innovation :

```text
alpha = 1 - 0.5 ** (1 / demi_vie)
var_t = (1 - alpha) * var_{t-1} + alpha * r_t^2
```

Demi-vies par defaut : 6 bougies (30 min) et 48 bougies (4 h). La volatilite est
par bougie, non annualisee.

### 3.4 Flux, frais, TVL (7)

| Feature | Formule | Commentaire |
|---|---|---|
| `volume_sol_log` | `ln(1 + max(0, V_t))` | volume courant |
| `volume_rel` | `V_t / mean(V_{t-47..t})` | 0 si la moyenne est nulle |
| `turnover_24h` | `mean(V_{t-47..t}) * 288 / TVL_t` | turnover journalier |
| `fee_rate` | `fee_rate` | fraction, pas des bps |
| `fee_yield_bar` | `fee_rate * V_t / TVL_t` | rendement brut de frais par bougie |
| `fee_yield_24h` | `fee_rate * turnover_24h` | rendement brut journalier |
| `fee_yield_cum` | `(claimed_x*P + claimed_y + pending_x*P + pending_y) / capital` | frais cumules / capital |

`fee_yield_*` est **brut** : tous les LP du pool sont supposes partager le volume.
Pour un rendement propre a l'agent, utiliser le modele de frais / la part de
liquidite hors de ce module.

### 3.5 TVL et concentration de liquidite (5)

| Feature | Formule |
|---|---|
| `tvl_sol_log` | `ln(1 + TVL_t)` |
| `liq_near_frac` | `sum(v_b pour abs(b - active) <= 10) / sum(v_b)` |
| `liq_hhi` | `sum((v_b / sum(v_b))^2)`, dans `[0, 1]` |
| `liq_near_value_log` | `ln(1 + liquidite_locale)` |
| `liq_total_value_log` | `ln(1 + liquidite_totale_des_bins)` |

`v_b` est la liquidite valorisee du bin `b`. Le rayon de 10 bins est configurable
via `FeatureConfigV2(liquidity_near_bins=...)`. Si la bin active est inconnue ou
si aucun bin n'est fourni, les features de concentration valent `0`.

### 3.6 Position et range (10)

| Feature | Formule | Commentaire |
|---|---|---|
| `has_position` | `1` si `lower` et `upper` sont definis | |
| `in_range` | `1` si `lower <= active <= upper` | surchargeable par `PositionState.in_range` |
| `pos_dist_active_bins` | `0` dans le range ; `active - lower` si `active < lower` ; `active - upper` si `active > upper` | distance signee en bins |
| `pos_dist_active_norm` | `clip(pos_dist_active_bins / W, -5, 5)` | distance normalisee |
| `pos_active_offset` | `clip((active - lower) / W, -5, 5)` | position du prix dans le range |
| `pos_width_bins` | `W` | largeur en bins |
| `pos_width_pct` | `exp(W * ln(1 + bin_step/10000)) - 1` | largeur geometrique en prix |
| `pos_side` | `+1` si `active < lower` (range au-dessus du prix, token-only) ; `-1` si `active > upper` (range sous le prix, SOL-only) ; sinon `0` | |
| `pos_value_frac` | `(token_amount*P + sol_amount) / equity`, borne `[0, 2]` | valeur de la position |
| `pending_fee_frac` | `(pending_token*P + pending_sol) / equity`, borne `[0, 2]` | frais non reclames |

Sans position : `has_position = 0`, `in_range = 0`, distances / largeur / cote /
parts de valeur = `0`.

### 3.7 Cout d'entree et capital (2)

| Feature | Formule |
|---|---|
| `entry_cost_ratio` | `entry_cost / capital`, borne `[0, 100]` |
| `capital_sol_log` | `ln(1 + capital)` |

Si `PositionState.entry_cost_sol` est fourni, il est utilise. Sinon, pour une
position ouverte, le cout est estime par :

```text
cout = open_cost_tx + POSITION_RENT
     + n_new_bin_arrays * (BIN_ARRAY_RENT + init_bin_array_cost)
```

Le loyer de position est rembourse a la fermeture ; il est inclus ici car il
immobilise du capital a l'ouverture.

### 3.8 PnL cumule (3)

| Feature | Formule | Commentaire |
|---|---|---|
| `pnl_cum` | priorite : `pnl_pct`, puis `pnl_sol / capital`, puis `equity / capital - 1` | fraction |
| `pnl_drawdown` | `pnl_cum - max(0, max_{s<=t} pnl_cum_s)` | `<= 0` |
| `time_since_open` | `clip(ln(1 + bars_depuis_ouverture) / ln(1 + 288), 0, 10)` | temps normalise |

L'instant d'ouverture est detecte automatiquement quand une position apparait ou
change de bornes ; il peut etre surcharge par `opened_bars` ou `opened_at`.
Le pic de PnL est conserve par l'extracteur jusqu'au `reset()`.

### 3.9 Regime (5)

| Feature | Formule |
|---|---|
| `regime_calm` | indicateur 0/1 |
| `regime_range` | indicateur 0/1 |
| `regime_trend` | indicateur 0/1 |
| `regime_crash` | indicateur 0/1 |
| `trend_strength` | `clip(ret_12 / (vol_fast * sqrt(12)), -10, 10)` |

Regles (dans cet ordre) :

```text
sigma12 = vol_fast * sqrt(12)

crash si ret_12 <= -max(2*sigma12, 0.02)
      ou (drawdown_recent <= -0.15
          et ret_12 <= -max(0.5*sigma12, 0.005))

trend si non crash
      et abs(trend_strength) >= 1.0
      et abs(ret_12) >= max(0.002, 0.5*sigma12)

calm  si non crash et non trend
      et (sigma12 <= 0.005 ou vol_fast <= 0.70*vol_slow)

range sinon
```

Les indicateurs sont mutuellement exclusifs (somme = 1). Les seuils sont des
priors non calibres ; ils sont centralises dans `FeatureExtractorV2.update` et
pourront etre rendus configurables dans une version ulterieure.

### 3.10 Inventaire token / SOL (5)

Soit `T = wallet_token + position_token` et `S = wallet_sol + position_sol`.

| Feature | Formule |
|---|---|
| `inv_token_frac` | `T*P / (T*P + S)` |
| `inv_sol_frac` | `S / (T*P + S)` |
| `inv_imbalance` | `2*inv_token_frac - 1`, dans `[-1, 1]` |
| `inventory_token_log` | `ln(1 + T)` |
| `inventory_sol_log` | `ln(1 + S)` |

Les frais non reclames ne sont pas inclus dans l'inventaire ; ils sont dans
`pending_fee_frac` et `fee_yield_cum`.

## 4. Normalisation

`DEFAULT_NORMALIZATION` applique des echelles metier (rendements ~2 %, volatilite
~2 %, TVL en log, etc.), centrees sur 0, puis un clip a `+/-5`. Les one-hot
(`has_position`, `in_range`, `regime_*`) ont une echelle fixe de 1.

Pour un entrainement, il est preferable d'ajuster les statistiques sur les
episodes d'entrainement uniquement :

```python
stats = fit_normalization(train_vectors)
payload = normalization_to_dict(stats)   # JSON
...
stats = normalization_from_dict(json.loads(path.read_text()))
x = normalize_features(vector, stats)
```

Ne pas ajuster sur la validation / le test : cela creerait une fuite.

## 5. Tests

Commande demandee :

```bash
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_features_v2.py -q
```

Resultat :

```text
..................................                                       [100%]
34 passed in 0.17s
```

Suite complete du projet :

```text
89 passed, 415 subtests passed in 3.27s
```

Les 34 tests couvrent :

- schema : 46 noms uniques, groupes coherents, shapes, `vectorize`, dict ;
- momentum : signes, valeurs exactes sur trajectoires synthetiques, warm-up ;
- drawdown : haut recent, champ `high`, valeur nulle au plus haut ;
- volatilite : calme vs pic, `vol_fast > vol_slow` apres choc ;
- flux : volume, volume relatif, turnover, fee rate, fee yield ;
- liquidite : concentration, HHI, bins bruts `(x, y, supply)`, bins invalides ;
- position : distance signee, offset, largeur en bins / en prix, cote, absence ;
- inventaire : fractions token/SOL, imbalance, logs ;
- PnL : `pnl_pct`, `pnl_sol`, drawdown, temps depuis l'ouverture ;
- cout d'entree : valeur fournie, estimation, effet du nombre de BinArray ;
- regimes : calm / range / trend / crash, one-hot exclusif ;
- robustesse : NaN, infinis, prix nul, largeur negative, bins enormes ;
- compatibilite : `LbPool` + `Position` reels ;
- normalisation : defaut, fit, clipping, serialisation, erreurs.

Le fichier de test est aussi executable avec :

```bash
/home/legrandmonarqque/mg2/bin/python -m unittest tests.test_features_v2 -v
```

Note environnement : `pytest` n'etait pas importable dans `mg2` au depart ; il a
ete installe dans `mg2/lib/python3.12/site-packages` (pytest 9.2.0) pour executer
la commande demandee. Aucune dependance n'a ete ajoutee au projet.

## 6. Apercu sur le dataset reel

Commande :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/features_v2_preview.py \
    --bars 500 --csv runs_agent/features_v2_preview.csv
```

Le script :

1. charge `runs/selected_dataset/manifest.json` ;
2. selectionne un token (ou `--pool` / `--name`) ;
3. convertit prix et volumes USD en SOL avec le ratio implicite
   `tvl_usd / tvl_sol` du manifeste ;
4. charge les bins on-chain et simule une position 50/50 ouverte a la bougie 48 ;
5. affiche min / max / moyenne / derniere valeur des 46 features, par groupe,
   puis la distribution des regimes et un controle des valeurs non finies.

Exemple (GATO, split val, 500 bougies, 403 bins snapshot) :

```text
Bougies          : 500 (ouverture a 48)
Bin step         : 100 | decimals: 6 | bins snapshot: 403
Fee rate         : 0.029426 | TVL: 1078.44 SOL
Capital          : 10 SOL | largeur: 20 bins
...
Regime (part des bougies):
  calm   22.60%
  range  28.40%
  trend  17.60%
  crash  31.40%

Normalisation par defaut (derniere bougie): min=-3.900 max=5.000 nan=0
Valeurs non finies dans les 500 vecteurs: 0
```

Sorties : `runs_agent/features_v2_preview.txt` et
`runs_agent/features_v2_preview.csv`.

Limite importante : les bins sont un **snapshot statique** au moment de la
collecte, pas la liquidite historique. Quand le prix s'eloigne du snapshot, la
concentration locale peut valoir 0 (c'est le cas dans l'exemple). Le script
sert a verifier les calculs et l'integration, pas a conclure sur un rendement.

## 7. Integration dans `env.py` (sans modifier le fichier)

### 7.1 Principe

Le chemin par defaut reste inchange : `features_v2` est optionnel. Pour l'activer,
il faut :

1. instancier un extracteur par environnement dans `reset()` ;
2. construire `MarketState` / `PoolState` / `PositionState` dans `_measure()` ;
3. concatener le vecteur v2 aux features v1 avant le one-hot d'action ;
4. adapter `window()` et la dimension d'entree du modele ;
5. normaliser avec des statistiques ajustees sur l'entrainement.

### 7.2 Conversions d'unites

Dans `env.py`, les montants internes sont en unités brutes :

- `p_ext` : lamports par token brut ;
- `pos_x`, `wallet_x` : tokens bruts ;
- `pos_y`, `wallet_y`, `equity_raw`, `open_cost` : lamports.

Pour rester en SOL / tokens humains :

```text
scale_token = 10 ** cfg.token_decimals
price_sol   = p_ext * scale_token / LAMPORTS_PER_SOL
token_human = token_raw / scale_token
sol_human   = lamports / LAMPORTS_PER_SOL
```

Si l'on prefere tout garder en unités brutes, il faut aussi exprimer `capital_sol`
et `entry_cost_sol` en lamports ; les ratios restent valides, mais les logs sont
decales.

### 7.3 Patch propose (non applique)

```python
# --- imports a ajouter dans env.py ---
from meteora_lp.chain import LAMPORTS_PER_SOL
from meteora_lp.dlmm.qmath import FEE_PRECISION
from meteora_lp.features_v2 import (
    N_FEATURES_V2,
    FeatureExtractorV2,
    MarketState,
    PoolState,
    PositionState,
    normalize_features,
    vectorize,
)

# --- EnvConfig (nouveaux champs, valeurs par defaut compatibles) ---
features_v2: bool = False
features_v2_normalized: bool = True
features_v2_stats: object | None = None   # NormalizationStats

# --- reset(), apres self.h0 = ... ---
self.feature_extractor_v2 = FeatureExtractorV2(
    default_capital_sol=self.capital_sol
)
self._last_entry_cost_sol = 0.0
self.n_features = N_FEATURES + (N_FEATURES_V2 if self.cfg.features_v2 else 0)

# --- _apply_action(), apres une ouverture reussie ---
self._last_entry_cost_sol = open_cost / LAMPORTS_PER_SOL
# et sur un retrait total :
# self._last_entry_cost_sol = 0.0

# --- _measure(), apres le calcul de pos_x, pos_y, pend_x, pend_y,
#     claimed_x, claimed_y, equity_raw, D et in_range ---
if cfg.features_v2:
    scale_token = 10.0 ** cfg.token_decimals
    price_sol = p_ext * scale_token / LAMPORTS_PER_SOL
    fee_rate_v2 = (
        cfg.observed_fee_rate
        if cfg.observed_fee_rate is not None
        else self.pool.total_fee_rate() / FEE_PRECISION
    )
    bins_sol = {
        bin_id: (b.liquidity_supply >> 64) / LAMPORTS_PER_SOL
        for bin_id, b in self.pool.bins.items()
        if b.liquidity_supply > 0
    }
    v2_position = PositionState(
        lower_bin=position.lower_bin_id if position is not None else None,
        upper_bin=position.upper_bin_id if position is not None else None,
        width=position.width if position is not None else 0,
        token_amount=pos_x / scale_token,
        sol_amount=pos_y / LAMPORTS_PER_SOL,
        pending_fee_token=pend_x / scale_token,
        pending_fee_sol=pend_y / LAMPORTS_PER_SOL,
        claimed_fee_token=claimed_x / scale_token,
        claimed_fee_sol=claimed_y / LAMPORTS_PER_SOL,
        wallet_token=self.wallet_x / scale_token,
        wallet_sol=self.wallet_y / LAMPORTS_PER_SOL,
        equity_sol=equity_raw / LAMPORTS_PER_SOL,
        entry_cost_sol=getattr(self, "_last_entry_cost_sol", 0.0),
        capital_sol=self.capital_sol,
        pnl_pct=D,
        opened_bars=float(self.since_reposition) if position is not None else 0.0,
        in_range=bool(in_range),
    )
    v2_vector = self.feature_extractor_v2.update(
        MarketState(
            price=price_sol,
            volume_sol=flow_sol,
            tvl_sol=self.tvl_sol,
            fee_rate=fee_rate_v2,
            bin_step=self.params.bin_step,
            active_bin=active,
            bins=bins_sol,
            high=price_sol,
            timestamp=minute * 60,
        ),
        pool=PoolState(
            active_bin=active,
            bin_step=self.params.bin_step,
            bins=bins_sol,
            tvl_sol=self.tvl_sol,
            fee_rate=fee_rate_v2,
            price=price_sol,
        ),
        position=v2_position,
    )
    v2_values = (
        normalize_features(v2_vector, cfg.features_v2_stats)
        if cfg.features_v2_normalized
        else vectorize(v2_vector)
    )
    features_block = np.concatenate(
        [np.asarray(features, dtype=np.float32), v2_values.astype(np.float32)]
    )
else:
    features_block = np.asarray(features, dtype=np.float32)

return np.concatenate([features_block, onehot])
```

`window()` doit alors utiliser `self.n_features` au lieu de `N_FEATURES` :

```python
stacked = np.zeros((ctx, self.n_features), dtype=np.float32)
```

### 7.4 Choix de PnL

Dans le patch, `pnl_pct=D` : le PnL suivi est le PnL **vs HODL** de
l'environnement actuel, et `capital_sol=self.capital_sol` sert de denominateur
pour `entry_cost_ratio` et `fee_yield_cum`.

Si l'on veut un PnL **vs capital initial** :

```python
# option A : laisser l'extracteur calculer equity / capital - 1
pnl_pct=None
capital_sol=self.h0 / LAMPORTS_PER_SOL

# option B : fournir explicitement
pnl_pct=(equity_raw - self.h0) / self.h0
```

Ne pas melanger les denominateurs dans une meme serie.

### 7.5 Checkpoints et modele

La dimension d'entree actuelle est `N_FEATURES` (features v1 + one-hot action).
Avec v2, elle devient `N_FEATURES + N_FEATURES_V2` (36 + 46 = 82 dans la
configuration actuelle). Consequences :

- les checkpoints existants ne peuvent pas etre charges tels quels : la premiere
  couche d'embedding attend 36 colonnes ;
- options propres :
  1. garder `features_v2=False` par defaut (recommande pour ne rien casser) ;
  2. entrainer un nouveau modele avec la dimension 82 ;
  3. warm-start avec une projection lineaire 36 -> 82 (non fournie ici).
- propager la dimension dans `meteora_lp/vec_env.py`, `meteora_lp/ppo.py` et les
  scripts d'entrainement / evaluation qui importent `N_FEATURES` ;
- ajouter la version des features dans les metadonnees du checkpoint.

La normalisation v2 doit etre appliquee de maniere identique en entrainement et
en evaluation. Sauvegarder `normalization_to_dict(stats)` a cote du checkpoint.

Le snippet ci-dessus a ete execute dans un script temporaire (non versionne) sur
un `LPEnv(EnvConfig(decisions=48, ctx=16))` pendant 10 pas : les 46 features sont
finies et la normalisation par defaut aussi. Le fichier `env.py` n'a pas ete
modifie.

### 7.6 Cout et precision

- `bins_sol` parcourt tous les bins a chaque decision. Pour un pool de quelques
  centaines de bins, le cout est faible ; sinon, passer uniquement les bins a
  +/-N et documenter que `liq_near_frac` / `liq_hhi` deviennent locaux.
- Le calcul des bins est exact pour les valeurs de `liquidity_supply` ; il ne
  remplace pas un historique de liquidite.
- `high=price_sol` utilise les cloturees de l'environnement. Pour un vrai
  drawdown intra-bougie, passer le plus haut de la bougie quand il est connu.
- `fee_yield_*` est brut ; le modele de frais / la part de liquidite doit etre
  applique separement si l'on veut un rendement propre a l'agent.

## 8. Limites

- Les seuils de regime sont des priors non calibres.
- Le fee yield est brut (tous LP), pas la part reelle de l'agent.
- La concentration de liquidite depend de la qualite du snapshot de bins ; dans
  l'apercu, le snapshot est statique et peut etre loin du prix courant.
- `entry_cost_sol` inclut le loyer de position, rembourse a la fermeture.
- Le fallback de `fee_rate`, `tvl_sol`, `active_bin` et `bins` reutilise la
  derniere valeur valide si l'entree courante est absente ou nulle. Pour un pool
  a frais strictement nuls, fournir explicitement `fee_rate=0` ne suffit pas a
  effacer un ancien taux : appeler `reset()` ou construire un extracteur dedie.
- Les features de PnL supposent une coherence d'unites entre `token_amount`,
  `sol_amount`, `price`, `capital_sol` et `equity_sol`.

## 9. Fichiers

| Fichier | Statut |
|---|---|
| `meteora_lp/features_v2.py` | nouveau, 46 features + vectorisation + normalisation |
| `scripts/features_v2_preview.py` | nouveau, apercu dataset reel |
| `tests/test_features_v2.py` | nouveau, 34 tests |
| `AGENT_REPORT.md` | ce rapport |
| `runs_agent/features_v2_preview.txt` | sortie de l'apercu |
| `runs_agent/features_v2_preview.csv` | 500 x 46 valeurs |

Aucun fichier de `meteora_lp/` existant, `scripts/` existant, `tests/` existant,
`runs/`, `models/` ou `vendor/` n'a ete modifie.
