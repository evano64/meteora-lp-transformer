# Rapport agent `actions` — espace d'action v2

Date : 2026-11-19  
Workspace : `/tmp/opencode/lp_agents/actions`  
Python : `/home/legrandmonarqque/mg2/bin/python`

## 1. Résumé

Un module indépendant `meteora_lp/actions_v2.py` définit un espace d'action plus fin
que celui de `meteora_lp/env.py`, sans importer ni modifier le fichier cœur :

- 8 largeurs : **1 bin**, 0.5 %, 1 %, 2 %, 5 %, 10 %, 20 %, 35 % ;
- 4 types : `keep`, `open_reposition`, `withdraw_partial` (25/50/75/100 %) et
  `withdraw_total` ;
- jusqu'à **2 positions par pool**, chaque ouverture ciblant un slot avec une
  allocation de capital de 25/50/75/100 % du total ;
- encodage entier bijectif de **970 actions**, plus un encodage factorisé en
  7 têtes pour PPO : `(kind, slot, width, side, shape, allocation, fraction)` ;
- fonctions pures de validation, de traduction largeur ↔ bins, de calcul de
  bornes, d'allocation entière de capital et de retrait partiel de parts ;
- 41 tests unitaires dédiés, 96 tests passent sur l'ensemble du dépôt.

Aucun fichier cœur (`env.py`, `hard_env.py`, `ppo.py`, `model.py`, `Position`,
`LbPool`) n'a été modifié. L'intégration est documentée en section 7.

## 2. Fichiers livrés

| Fichier | Rôle |
|---|---|
| `meteora_lp/actions_v2.py` | Module autonome : constantes, dataclasses, validation, traduction, encodage, allocation. |
| `tests/test_actions_v2.py` | 41 tests unitaires (bornes, arrondis, fractions, allocations, bijection, contexte). |
| `scripts/actions_v2_demo.py` | Démo hors ligne sur GTA6-SOL et mihao-SOL, sortie JSON optionnelle. |
| `AGENT_REPORT.md` | Ce rapport, dont les hooks d'intégration dans `env.py`. |
| `runs_agent/actions_v2_demo.json` | Résumé JSON produit par la démo (sortie, pas un fichier cœur). |
| `runs_agent/actions_v2_demo.out` | Trace console de la démo. |

Le venv `mg2` ne contenait pas `pytest`. `pytest 9.2.0` (et ses dépendances pures
Python) a été ajouté dans son `site-packages` pour exécuter exactement la commande
demandée. Aucun fichier du projet n'a été touché pour cela.

## 3. Nouvel espace d'action

### 3.1 Largeurs

`WIDTH_PCTS = (None, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35)`  
`None` signifie **1 bin**, indépendamment du `bin_step` de la pool. Les autres
largeurs sont converties par :

```text
bins = min(70, ceil(log1p(pct) / log1p(bin_step / 1e4)))
```

Résultats mesurés pour GTA6-SOL et mihao-SOL (benchmark), tous deux en `bin_step=20`
(0.2 % par bin) :

| Index | Libellé | Demandé | Bins | Largeur réelle | Range centré sur GTA6 (`active=-4537`) |
|---:|---|---:|---:|---:|---|
| 0 | 1 bin | 1 bin | 1 | 0.20 % | `[-4537, -4537]` |
| 1 | 0.5 % | 0.50 % | 3 | 0.60 % | `[-4538, -4536]` |
| 2 | 1 % | 1.00 % | 5 | 1.00 % | `[-4539, -4535]` |
| 3 | 2 % | 2.00 % | 10 | 2.02 % | `[-4541, -4532]` |
| 4 | 5 % | 5.00 % | 25 | 5.12 % | `[-4549, -4525]` |
| 5 | 10 % | 10.00 % | 48 | 10.07 % | `[-4560, -4513]` |
| 6 | 20 % | 20.00 % | 70 | 15.01 % | `[-4571, -4502]` (plafonné, 92 bins demandés) |
| 7 | 35 % | 35.00 % | 70 | 15.01 % | `[-4571, -4502]` (plafonné, 151 bins demandés) |

Le problème initial est donc bien corrigé : sur GTA6, **0.5 % = 3 bins**, **1 % = 5
bins** et **2 % = 10 bins** ; la largeur **1 bin** existe séparément. La largeur est
désormais relative au `bin_step`, donc 1 bin vaut 0.2 % sur GTA6 et 1 % sur une pool
à `bin_step=100` : c'est le comportement voulu, mais il doit être explicite dans les
features et les benchmarks.

Les largeurs 20 % et 35 % saturent à 70 bins sur les pools à petit `bin_step` (≈15 %
réels). `validate_action` émet un avertissement non bloquant lorsqu'il y a
plafonnement.

### 3.2 Types d'action

| Type | Encodage | Sémantique |
|---|---:|---|
| `keep` | `0` | Ne rien faire. Aucun coût. |
| `withdraw_total` | `1` | Fermer **tous** les slots : retrait, claim, remboursement des loyers. |
| `open_reposition` | `2..961` | Ouvrir un slot vide ou remplacer le slot occupé ciblé (`slot` 0/1). |
| `withdraw_partial` | `962..969` | Retirer 25/50/75/100 % des parts du slot ciblé. 100 % ferme ce slot uniquement. |

La distinction entre `withdraw_partial(100 %)` et `withdraw_total` est volontaire :
avec deux positions, le premier ne ferme qu'un slot, le second les ferme tous.

### 3.3 Multi-position et allocation

- `MAX_POSITIONS = 2`.
- Une action cible **un slot** ; le portefeuille courant est représenté par une
  séquence d'au plus 2 fractions (par exemple `(0.5, 0.25)`).
- Une ouverture porte une allocation dans `(0.25, 0.5, 0.75, 1.0)` du capital total.
  L'allocation du slot ciblé est **remplacée** ; les autres slots conservent la leur.
- `validate_portfolio` impose : au plus 2 slots, chaque fraction dans `[0, 1]`,
  somme ≤ 1. Les slots sont indépendants : `(0.0, 0.5)` est valide, donc fermer le
  slot 0 ne rénumérote pas le slot 1.
- `validate_action(..., positions=...)` vérifie qu'une ouverture ne dépasse pas le
  capital disponible après les autres slots, et qu'un retrait cible un slot occupé.
- Un retrait partiel crée des fractions intermédiaires (25 % de 50 % laisse 37.5 %) :
  les allocations courantes ne sont donc **pas** limitées à la grille 25/50/75/100.
- `allocate_capital(total, allocations)` répartit un capital entier (lamports) au
  plus fort reste, avec une somme exactement égale à
  `floor(total × somme des fractions)` et un reliquat `idle` explicite.

### 3.4 Encodage entier

```text
0                                              keep
1                                              withdraw_total
2 + slot*480 + width*60 + side*12 + shape*4 + allocation
                                               open/reposition
962 + slot*4 + fraction                        withdraw_partial
```

Avec `slot ∈ {0,1}`, `width ∈ [0,7]`, `side ∈ [0,4]`, `shape ∈ [0,2]`,
`allocation ∈ [0,3]`, `fraction ∈ [0,3]`. Taille : `1 + 1 + 960 + 8 = 970`.
`decode_action(encode_action(a)) == a` pour toute action constructible ; les 970
indices sont couverts par le test exhaustif.

Exemples produits par la démo :

| Index | Action |
|---:|---|
| `0` | `keep` |
| `1` | `withdraw_total` |
| `27` | slot 0, 1 bin, centre, spot, 50 % |
| `211` | slot 0, 2 %, centre, curve, 50 % |
| `500` | slot 1, 1 bin, cote 25 %, curve, 75 % |
| `550` | slot 1, 0.5 %, au-dessus, bidask, 25 % |
| `689` | slot 1, 2 %, centre, spot, 100 % (invalide avec positions 25 % / 75 %) |
| `962` | retrait partiel slot 0, 25 % |
| `969` | retrait partiel slot 1, 100 % (fermeture du slot) |

### 3.5 Encodage factorisé pour PPO

`FACTORIZED_HEAD_SIZES = (4, 2, 8, 5, 3, 4, 4)` soit 30 dimensions :

| Tête | Taille | Active pour |
|---|---:|---|
| `kind` | 4 | toujours |
| `slot` | 2 | open/reposition, withdraw_partial |
| `width` | 8 | open/reposition |
| `side` | 5 | open/reposition |
| `shape` | 3 | open/reposition |
| `allocation` | 4 | open/reposition |
| `fraction` | 4 | withdraw_partial |

`head_indices(action)` et `action_from_heads(heads)` font l'aller-retour. Les têtes
inactives valent 0 et doivent être **masquées** dans la log-probabilité PPO.

## 4. API pure

| Fonction | Rôle |
|---|---|
| `width_bins(width_index, bin_step, max_bins=70)` | Largeur → bins, avec plafond. |
| `required_bins(width_index, bin_step)` | Bins nécessaires avant plafond (utile pour l'avertissement). |
| `bins_to_pct(bins, bin_step)` | Bins → fraction de prix réelle. |
| `range_bounds(active_bin, width, side)` | Bornes inclusives `(lower, upper)`, largeur exacte. |
| `validate_action(action, *, bin_step, active_bin, positions, max_bins)` | Validation structurelle et contextuelle ; retourne `ValidationResult` booléen. |
| `validate_portfolio(positions)` | Règles d'allocation : bornes, somme, slots indépendants. |
| `encode_action(action)` / `decode_action(index)` | Bijection entier ↔ action. |
| `action_space_size()` | `970`. |
| `describe_action(action, *, bin_step, active_bin)` | Description française, avec bins et bornes si disponibles. |
| `keep`, `open_reposition`, `withdraw_partial`, `withdraw_total` | Constructeurs validés. |
| `allocate_capital(total, allocations)` | Allocation entière au plus fort reste, avec `idle`. |
| `withdraw_shares(shares, fraction)` | Parts à retirer par bin, somme exacte, sans dépasser les parts détenues. |
| `head_indices` / `action_from_heads` | Encodage factorisé PPO. |
| `iter_actions()` | Itère les 970 actions dans l'ordre des indices. |

`ValidationResult` contient `valid`, `action`, `errors`, `warnings`, `bins` et
`bounds`. Il est utilisable directement dans un `if`. Les erreurs sont levées tôt
pour les entrées structurellement impossibles ; la validation contextuelle, elle,
retourne des erreurs au lieu de lever, afin que l'environnement puisse rejeter une
action sans crash.

## 5. Tests

Commande demandée :

```bash
cd /tmp/opencode/lp_agents/actions
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_actions_v2.py -q
```

Résultat :

```text
41 passed
```

Couverture :

- **Bijection** : les 970 indices sont décodés, ré-encodés à l'identique, validés,
  et passent l'aller-retour par les 7 têtes factorisées.
- **Arrondis de bins** : valeurs exactes pour `bin_step` 1, 20 et 100 ; monotonie ;
  plafond 70 ; propriété `bins_to_pct(bins-1) < pct ≤ bins_to_pct(bins)` pour les
  largeurs non plafonnées.
- **Bornes** : largeur exacte pour 1..70 bins et les 5 côtés ; côtes 0 et 1 exactes ;
  1 bin centré = bin active ; symétrie des largeurs impaires centrées ; distinction
  des côtés 25/75 sur une largeur de 2.
- **Fractions** : rejet des fractions hors 25/50/75/100, du plan manquant, du plan
  interdit pour `keep`, des slots hors bornes.
- **Allocations** : somme ≤ 1, slots indépendants (`(0.0, 0.5)` valide), capital
  disponible après les autres slots, allocation entière exacte (plus fort reste),
  `idle`.
- **Retrait partiel** : somme retirée = `floor(total × fraction)`, aucune part
  sur-retirée, 100 % = toutes les parts.
- **Contexte** : retrait d'un slot vide refusé, avertissement à 100 %, slot ignoré
  pour `withdraw_total`, plafonnement non bloquant, `bin_step`/`active_bin` invalides.
- **Scénario bout en bout** : ouverture 50 %, ajout d'un second slot à 25 %, retrait
  partiel, réallocation à 75 %, rejet d'une allocation à 100 %, retrait total.

Suite complète du dépôt :

```text
96 passed, 415 subtests passed
```

## 6. Démo

```bash
cd /tmp/opencode/lp_agents/actions
/home/legrandmonarqque/mg2/bin/python scripts/actions_v2_demo.py
```

La démo est hors ligne et lit :

- `runs/gta6_meta.json` : `bin_step=20`, `active_id=-4537`, snapshot on-chain ;
- `runs/bench_mihao_test.json` : `bin_step=20`, premier close du benchmark, d'où une
  bin active illustrative `-629` (le benchmark ne stocke pas la bin active).

Elle affiche la décomposition de l'espace, les largeurs traduites pour les deux
pools, neuf scénarios décodés/validés par pool (dont deux volontairement invalides),
l'allocation de 10 SOL sur deux slots et un retrait partiel de 10 bins. Extrait :

```text
GTA6-SOL   bin_step=20 active=-4537
mihao-SOL  bin_step=20 active=-629 (approx.)

[ 27] open slot 0 : 1 bin centre, spot, 50 %
      open/reposition slot 0 | largeur 1 bin | cote 50% | forme spot | allocation 50% | 1 bin(s) | soit 0.20 % | bins [-4537, -4537]
[211] reposition slot 0 : 2 % centre, curve, 50 %
      ... | 10 bin(s) | bins [-4541, -4532]
[962] withdraw partiel slot 0 : 25 %
      withdraw_partial slot 0 : retirer 25%
[689] invalide : slot 1 a 100 % avec slot 0 a 25 %
      INVALIDE | allocation 100% > capital disponible 75% pour le slot 1

Allocation 10 SOL (50 % / 25 %) : 5.000 SOL / 2.500 SOL, tresorerie 2.500 SOL
Retrait 25 % d'une position de 10 x 1 000 000 parts : 2 500 000 parts
Bijection encode/decode sur 970 actions : OK
```

Le résumé complet est écrit dans `runs_agent/actions_v2_demo.json` et la trace
console dans `runs_agent/actions_v2_demo.out`.

## 7. Intégration dans `env.py` (hooks, non appliqués)

Cette section est une spécification pour le coordinateur. **Aucun de ces changements
n'est appliqué dans le dépôt de l'agent.**

### 7.1 Versionner plutôt que casser

`env.py` exporte aujourd'hui `WIDTH_PCTS`, `ACTION_TYPES` et `ACTION_HEAD_SIZES`,
utilisés par `model.py`, `ppo.py` et plusieurs scripts (`simulate_fixed_range.py`
importe `WIDTH_PCTS`). Recommandation :

1. garder les constantes legacy intactes pendant la migration ;
2. ajouter des constantes versionnées :

```python
# env.py
from meteora_lp.actions_v2 import (
    FACTORIZED_HEAD_SIZES,
    MAX_POSITIONS,
    WIDTH_PCTS as WIDTH_PCTS_V2,
    SIDE_FRACTIONS,
    SHAPES,
    Action,
    ActionKind,
    decode_action,
    head_indices,
    range_bounds,
    validate_action,
    width_bins,
)

ACTION_HEAD_SIZES_V2 = FACTORIZED_HEAD_SIZES  # (4, 2, 8, 5, 3, 4, 4)
N_FEATURES_V2 = 27 + sum(ACTION_HEAD_SIZES_V2)  # 57 avec les features proposees
```

3. ne basculer `ACTION_HEAD_SIZES` vers `ACTION_HEAD_SIZES_V2` qu'après avoir mis à
   jour `model.py`, `ppo.py` et les checkpoints ;
4. taguer les checkpoints (`"action_space": "v2"`) pour éviter de charger un ancien
   modèle avec les nouvelles têtes.

### 7.2 État multi-position

Remplacer `self.position: Position | None` par deux slots :

```python
# reset()
self.positions: list[Position | None] = [None] * MAX_POSITIONS
self.position_alloc: list[float] = [0.0] * MAX_POSITIONS  # valeur / equity
self.rent_locked = 0

@property
def position(self) -> Position | None:
    """Compatibilite lecture : premiere position ouverte."""
    for position in self.positions:
        if position is not None:
            return position
    return None
```

`rent_locked` doit rester égal à `POSITION_RENT × nombre de slots ouverts`.
`_close_position(self, slot)` remplace `_close_position(self)` : retrait, claim,
remboursement du loyer du slot, puis `self.positions[slot] = None` et
`self.position_alloc[slot] = 0.0`.

### 7.3 Application d'une action v2

Table de correspondance :

| Action v2 | Opérations env | Coûts |
|---|---|---|
| `KEEP` | aucune | 0 |
| `OPEN_REPOSITION` slot `s` | fermer `s` s'il est occupé, ouvrir une `Position`, déposer le budget | `close_cost` + `open_cost` + `POSITION_RENT` + loyers des nouveaux BinArray |
| `WITHDRAW_PARTIAL` slot `s`, fraction `f<1` | `position.withdraw_fraction(pool, f)`, créditer le wallet | 1 transaction `remove_liquidity` |
| `WITHDRAW_PARTIAL` slot `s`, `f=1` | fermer `s` | `close_cost` |
| `WITHDRAW_TOTAL` | fermer tous les slots occupés | `n_open × close_cost`, remboursement `n_open × POSITION_RENT` |

Pseudo-code de `_apply_action_v2` :

```python
def _apply_action_v2(self, action: Action) -> bool:
    if action.kind is ActionKind.KEEP:
        return False

    if action.kind is ActionKind.WITHDRAW_TOTAL:
        executed = False
        for slot in range(MAX_POSITIONS):
            if self.positions[slot] is not None:
                self._close_position(slot)
                executed = True
        return executed

    if action.kind is ActionKind.WITHDRAW_PARTIAL:
        position = self.positions[action.slot]
        if position is None:
            return False
        if action.fraction >= 1.0:
            self._close_position(action.slot)
            return True
        unit_cost = self.fees.tx_cost(CLOSE_POSITION_TXS[0])  # remove_liquidity
        if self.gas < unit_cost:
            return False
        out_x, out_y = position.withdraw_fraction(self.pool, action.fraction)
        if out_x == 0 and out_y == 0:
            return False  # trop petite position pour un retrait partiel
        self.wallet_x += out_x
        self.wallet_y += out_y
        self.position_alloc[action.slot] *= 1.0 - action.fraction
        self.gas -= unit_cost
        return True

    plan = action.plan
    assert plan is not None
    slot = action.slot
    width = width_bins(plan.width, self.params.bin_step)
    lower, upper = range_bounds(self.pool.active_id, width, plan.side)
    new_arrays = self._new_bin_arrays(lower, upper)
    has_position = self.positions[slot] is not None
    refund = POSITION_RENT if has_position else 0
    close_cost = self.fees.close_cost() if has_position else 0
    open_cost = self.fees.open_cost() + POSITION_RENT + len(new_arrays) * (
        BIN_ARRAY_RENT + self.fees.bin_array_cost()
    )
    if self.gas + refund < close_cost + open_cost:
        return False
    if has_position:
        self._close_position(slot)

    # Budget : fraction de l'equity, split X/Y selon le cote.
    equity = self.snapshot[0] if self.snapshot is not None else self.h0
    budget = int(plan.allocation * equity)
    value_y = int(budget * plan.side)
    value_x = budget - value_y
    minute = self.decision * self.cfg.minutes_per_decision
    dx = min(self.wallet_x, int(value_x / self._p_ext_raw(minute)))
    dy = min(self.wallet_y, value_y)
    scale = min(
        1.0,
        self.wallet_x / dx if dx else 1.0,
        self.wallet_y / dy if dy else 1.0,
    )
    dx, dy = int(dx * scale), int(dy * scale)
    if dx == 0 and dy == 0:
        return False

    position = Position.open(lower, width)
    used_x, used_y = position.deposit(self.pool, dx, dy, plan.shape)
    if used_x == 0 and used_y == 0:
        return False
    self.wallet_x -= used_x
    self.wallet_y -= used_y
    self.positions[slot] = position
    used_value = used_x * self._p_ext_raw(minute) + used_y
    self.position_alloc[slot] = used_value / max(equity, 1.0)
    self.rent_locked += POSITION_RENT
    self.gas -= open_cost
    self.bin_arrays_init.update(new_arrays)
    self.repositions += 1
    self.since_reposition = 0
    return True
```

Points d'attention :

- le budget est calculé **après** la fermeture éventuelle du slot ciblé, mais avant
  l'ouverture ; les autres slots ne sont pas touchés ;
- le split X/Y par `plan.side` est une approximation : la composition réelle du
  wallet et les arrondis de `Position.deposit` peuvent réduire le montant utilisé ;
  `used_x/used_y` font foi ;
- `validate_action(..., positions=...)` doit être appelé **avant** `_apply_action_v2`
  avec les fractions mark-to-market courantes (`position_alloc` recalculé dans
  `_measure`) ;
- `executed` doit rester `False` pour `keep`, slot vide, budget nul ou gaz
  insuffisant ; les scripts d'évaluation s'appuient dessus.

Pour le coût unitaire du retrait partiel, ajouter `CLOSE_POSITION_TXS` à l'import de
`meteora_lp.chain` dans `env.py` (ou remplacer par `Transaction("remove_liquidity",
189_086)` si l'on préfère ne pas exposer la constante).

### 7.4 Retrait partiel : `Position.withdraw_fraction`

La seule modification nécessaire dans le moteur DLMM est une méthode sur `Position`
(fichier `meteora_lp/dlmm/position.py`, hors périmètre de cet agent). Elle doit
accruer les frais **avant** de réduire les parts, puis retirer les parts par bin :

```python
def withdraw_fraction(self, pool: LbPool, fraction: float) -> tuple[int, int]:
    """Retire une fraction des parts de chaque bin (frais non reclames)."""
    from meteora_lp.actions_v2 import withdraw_shares

    self._accrue(pool)
    out = withdraw_shares(self.shares, fraction)
    out_x = out_y = 0
    for i, bin_id in enumerate(self.bin_ids()):
        take = out[i]
        if take == 0:
            continue
        b = pool.bins[bin_id]
        ox = take * b.amount_x // b.liquidity_supply
        oy = take * b.amount_y // b.liquidity_supply
        b.amount_x -= ox
        b.amount_y -= oy
        b.liquidity_supply -= take
        self.shares[i] -= take
        out_x += ox
        out_y += oy
        if b.liquidity_supply == 0:
            pool.retire_bin(bin_id)
    pool.reserve_x -= out_x
    pool.reserve_y -= out_y
    return out_x, out_y
```

Sans `_accrue` avant le retrait, les frais accumulés depuis le dernier checkpoint
sont perdus ou attribués au mauvais propriétaire. C'est le point le plus sensible de
l'intégration. Un test doit vérifier que le total des parts diminue exactement de
`sum(withdraw_shares(shares, f))` et que les frais pendants sont inchangés.

Cas limite : une position d'une seule part à 25 % peut produire un retrait de 0 part
(`floor(1 × 0.25) = 0`). Dans ce cas, `_apply_action_v2` doit considérer l'action
comme non exécutée (ou simuler un échec de transaction selon le modèle d'exécution)
et ne pas débiter le gaz inutilement.

### 7.5 Observations et `N_FEATURES`

Minimum viable : conserver les 19 features scalaires actuelles et remplacer le
one-hot de 16 dimensions par le one-hot factorisé de 30 dimensions.

Recommandé pour le multi-position : 27 scalaires + 30 = **57 features**.

| Ajout proposé | Sens |
|---|---|
| `has_position_1`, `in_range_1` | état du slot 1 |
| `dist_low_1`, `dist_high_1` | distances du slot 1 aux bornes |
| `width_pct_1` | largeur du slot 1 |
| `alloc_0`, `alloc_1` | valeur mark-to-market de chaque slot / equity |
| `n_positions / 2` | occupation |

```python
FEATURE_NAMES_V2 = (
    # 19 features existantes (slot 0 / agregat)
    "abs_ret_interval", "vol_fast", "vol_slow", "flow_ratio", "swap_count",
    "fee_rate", "log_priority", "bin_step", "log_capital", "in_range",
    "has_position", "dist_low", "dist_high", "width_pct", "since_reposition",
    "frac_position", "frac_token", "unclaimed_fee", "fees_interval",
    # 8 features multi-position
    "has_position_1", "in_range_1", "dist_low_1", "dist_high_1",
    "width_pct_1", "alloc_0", "alloc_1", "n_positions",
)
N_FEATURES_V2 = len(FEATURE_NAMES_V2) + sum(FACTORIZED_HEAD_SIZES)  # 27 + 30 = 57
```

Les features `in_range`, `has_position`, `dist_low`, `dist_high`, `width_pct`
existantes deviennent celles du slot 0 (`has_position` peut rester « au moins une
position »). Dans `last_info`, ajouter :

```python
self.last_info["positions_open"] = sum(p is not None for p in self.positions)
self.last_info["allocations"] = tuple(self.position_alloc)
self.last_info["in_range_by_slot"] = tuple(...)
```

Pour le one-hot de la dernière action, ne pas encoder les têtes inactives avec
`head_indices` brut (elles valent 0 et feraient croire à « slot 0, 1 bin, spot,
25 % »). Il faut zéroter les dimensions inactives :

```python
kind = action.kind
active = [
    True,
    kind in (ActionKind.OPEN_REPOSITION, ActionKind.WITHDRAW_PARTIAL),
    kind is ActionKind.OPEN_REPOSITION,
    kind is ActionKind.OPEN_REPOSITION,
    kind is ActionKind.OPEN_REPOSITION,
    kind is ActionKind.OPEN_REPOSITION,
    kind is ActionKind.WITHDRAW_PARTIAL,
]
onehot = np.zeros(sum(FACTORIZED_HEAD_SIZES), dtype=np.float32)
offset = 0
for size, index, is_active in zip(FACTORIZED_HEAD_SIZES, head_indices(action), active):
    if is_active:
        onehot[offset + index] = 1.0
    offset += size
```

### 7.6 Modèle et PPO

`model.py` lit `ACTION_HEAD_SIZES` : avec `ACTION_HEAD_SIZES_V2`, il crée
automatiquement 7 têtes. Les changements à faire dans `ppo.py` :

1. `actions` passe de `(n, horizon, 4)` à `(n, horizon, 7)` ;
2. `log_prob_and_entropy` masque les têtes selon le type :

```python
def log_prob_and_entropy(logits, actions):
    kind = actions[:, 0]
    is_open = (kind == 1).float()
    is_partial = (kind == 2).float()
    masks = [
        torch.ones_like(is_open),
        torch.clamp(is_open + is_partial, 0, 1),
        is_open,
        is_open,
        is_open,
        is_open,
        is_partial,
    ]
    logp = torch.zeros_like(is_open)
    entropy = torch.zeros_like(is_open)
    for column, (head, mask) in enumerate(zip(logits, masks)):
        dist = Categorical(logits=head)
        logp = logp + mask * dist.log_prob(actions[:, column])
        entropy = entropy + mask * dist.entropy()
    return logp, entropy
```

3. `REPOSITION = ACTION_TYPES.index("reposition")` devient
   `OPEN_KIND = 1` ; le compteur de repositionnements teste `actions[:, 0] == 1`
   **et** `info["executed"]` ;
4. `ppo_update` remplace `reshape(-1, 4)` par `reshape(-1, 7)` ;
5. `sample_actions` peut continuer à échantillonner les 7 têtes ; les têtes
   inactives n'entrent ni dans la log-probabilité ni dans l'entropie. Une variante
   plus efficace échantillonne conditionnellement, mais elle complique le rollout.

### 7.7 Checkpoints et évaluation des anciennes politiques

Un checkpoint v4 a 4 têtes `(3, 5, 5, 3)` et `N_FEATURES=35` : il n'est **pas**
compatible avec les 7 têtes et 57 features. Deux options :

1. **Repartir de zéro** (recommandé) : nouvelle version de modèle, nouveaux
   checkpoints, comparaison sur GTA6/mihao avec les mêmes graines.
2. **Warm-start du tronc** : filtrer les clés incompatibles avant
   `load_state_dict` :

```python
state = torch.load(old_checkpoint, map_location=device)["model"]
filtered = {
    key: value
    for key, value in state.items()
    if not key.startswith("heads.") and not key.startswith("in_proj.")
}
model.load_state_dict(filtered, strict=False)
```

Les clés `encoder.*`, `pos`, `norm`, `value` sont réutilisables ; `in_proj` change
de forme avec `N_FEATURES`, les têtes sont réinitialisées.

Pour **évaluer** une ancienne politique dans le nouvel env, utiliser un adaptateur
sans réentraînement :

```python
LEGACY_WIDTH_TO_V2 = (3, 4, 5, 6, 7)  # 2/5/10/20/35 % -> index v2

def legacy_action_to_v2(action) -> Action:
    a_type, a_width, a_side, a_shape = (int(v) for v in action)
    if a_type == 0:
        return keep()
    if a_type == 2:
        return withdraw_total()
    return open_reposition(
        slot=0,
        width=LEGACY_WIDTH_TO_V2[a_width],
        side=SIDE_FRACTIONS[a_side],
        shape=SHAPES[a_shape],
        allocation=1.0,
    )
```

Cette traduction est volontairement conservatrice : slot 0, allocation 100 %, pas de
1 bin ni de retrait partiel. Elle permet de rejouer les baselines v4/v5 sur le même
moteur, mais pas de prétendre que l'ancienne politique exploite le nouvel espace.

### 7.8 Checklist d'intégration

1. Ajouter `actions_v2.py` et ses tests (fait ici).
2. Ajouter `Position.withdraw_fraction` + test de conservation des parts et des frais.
3. Refactorer `LPEnv.reset` et `LPEnv._measure` vers `self.positions[2]`, garder la
   propriété `position` en lecture pour les scripts existants.
4. Ajouter `_apply_action_v2` et router `step` selon un flag
   `EnvConfig.action_space = "v1" | "v2"` pendant la transition.
5. Mettre à jour `hard_env.py` (`HardTokenEnv.step` décode 7 têtes, filtre
   `chute` sur `OPEN_REPOSITION`).
6. Mettre à jour `ppo.py` (7 têtes, masques) et `vec_env.py` (shape d'actions).
7. Ajouter les features multi-position et passer `N_FEATURES` à 57.
8. Réentraîner ou warm-start ; taguer les checkpoints `"action_space": "v2"`.
9. Mettre à jour `scripts/simulate_fixed_range.py` qui importe `WIDTH_PCTS`, et les
   scripts de benchmark qui pré-supposent 4 têtes.
10. Valider les invariants : `rent_locked == POSITION_RENT × n_open`, réserves du
    pool, PnL qui télescope, allocations ≤ 1 à chaque pas.

## 8. Limites et risques

- **L'espace d'action encode une intention, pas une exécution.** `validate_action`
  ne connaît ni le gaz, ni les loyers, ni les soldes de tokens, ni le prix
  d'exécution. `_apply_action_v2` reste la source de vérité et doit retourner
  `executed=False` en cas d'échec.
- **Retrait partiel on-chain.** `withdraw_shares` répartit au plus fort reste ; le
  programme DLMM peut arrondir différemment (retrait en bps, troncature par bin).
  Avant production, valider la méthode contre LiteSVM/on-chain, pas seulement contre
  le modèle Python.
- **Allocations mark-to-market.** Une allocation validée à 50 % peut dériver avec le
  prix. `positions` doit être recalculé à chaque décision ; sinon une allocation
  peut dépasser 100 % après une baisse de l'equity.
- **Largeurs saturées.** 20 % et 35 % valent tous deux 70 bins (≈15 %) sur GTA6.
  Pour couvrir davantage, il faudrait répartir le range sur deux positions ; ce
  n'est pas fait ici. Le warning de plafonnement est explicite.
- **1 bin est relatif au bin step.** Sur une pool à `bin_step=100`, 1 bin vaut 1 %.
  Les benchmarks doivent donc toujours reporter le `bin_step` avec la largeur.
- **Coût du multi-position.** Deux positions doublent les loyers de position et les
  frais de fermeture ; les petits budgets (25 %) peuvent être dominés par les coûts
  fixes. La simulation devra le mesurer, pas le supposer.
- **Espace plus grand.** 970 actions contre 77 combinaisons effectives legacy
  (1 keep + 1 withdraw + 75 repositionnements). L'encodage factorisé et le masquage
  conditionnel sont nécessaires pour que PPO n'explore pas les têtes inactives ;
  sinon l'entropie explose et l'apprentissage ralentit.
- **Pas de réseau, pas de trading réel.** La démo lit uniquement des fichiers locaux ;
  aucune transaction n'est construite ni envoyée.

## 9. Reproductibilité

```bash
cd /tmp/opencode/lp_agents/actions

# Tests dédiés
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_actions_v2.py -q

# Suite complète
/home/legrandmonarqque/mg2/bin/python -m pytest -q

# Démo GTA6 + mihao
/home/legrandmonarqque/mg2/bin/python scripts/actions_v2_demo.py

# Sorties
# runs_agent/actions_v2_demo.json
# runs_agent/actions_v2_demo.out
```
