# AGENT_REPORT — indexer_state

Reconstruction exacte de l'etat des bins DLMM a partir d'un snapshot initial et
d'evenements normalises, agregation 5 minutes et ecriture Parquet.

## Resumé

Livrables :

| Fichier | Role |
|---|---|
| `meteora_lp/indexer/reconstruct.py` | Etat des bins, swaps multi-bins, add/remove/claims/positions, invariants, chargement snapshot/evenements |
| `meteora_lp/indexer/aggregate.py` | Agregation 5 minutes, schemas Parquet, ecriture streaming, manifest |
| `scripts/indexer/build_tables.py` | CLI de bout en bout (snapshot + events -> 4 tables Parquet) |
| `tests/test_indexer_state.py` | 53 tests synthetiques, parite avec le moteur coeur, Parquet, CLI |
| `AGENT_REPORT.md` | Ce rapport |

Aucun fichier coeur (`meteora_lp/dlmm/*`, `env.py`, etc.) n'a ete modifie. Le
moteur reutilise `qmath`, `LbPool` / `Position` en lecture seule pour la formule
de mint et la repartition Spot/Curve/BidAsk.

## Etat de l'art du module

`StateEngine` maintient pour chaque bin :

- `amount_x`, `amount_y` (unites brutes) ;
- `supply` (parts de liquidite Q64.64, u128) ;
- `tracked` (parts attribuees a des positions observees) ;
- `unattributed` (parts du snapshot initial dont le proprietaire est inconnu) ;
- `fee_x_per_share`, `fee_y_per_share` (frais LP par part, Q64.64).

Invariant de supply : `tracked + unattributed == supply` pour chaque bin.

Reserves equivalentes du coffre :

```
reserve_x = somme(bins.amount_x) + frais_lp_non_reclames_x
            + frais_protocole_x + offset_initial_x
reserve_y = somme(bins.amount_y) + frais_lp_non_reclames_y
            + frais_protocole_y + offset_initial_y
```

Les frais hote / limit order sont consideres payes immediatement et exclus des
reserves. Les frais protocole restent dans le coffre jusqu'a un retrait (non
modelise).

## Interface d'entree exacte pour le decodeur

### 1. Snapshot initial

Format JSON recommande (`InitialPoolState`) :

```json
{
  "pool": "5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv",
  "bin_step": 20,
  "active_bin": -4537,
  "timestamp": 1793285700000,
  "reserve_x": "2105159727830893",
  "reserve_y": "1253311880338",
  "token_x_decimals": 9,
  "token_y_decimals": 9,
  "token_x_mint": "...",
  "token_y_mint": "...",
  "bins": {
    "-4537": [9668827645057, 0, "20517520962439530465190922574"],
    "-4536": [9631258146850, 0, "20387848373637298047395681919"]
  }
}
```

- `bins` accepte aussi une liste d'objets
  `{"bin_id": -4537, "amount_x": ..., "amount_y": ..., "supply": ...}`.
- Le format historique `{ "-4970": [amount_x, amount_y, supply], ... }`
  (`runs/gta6_bins.json`) est accepte ; fournir alors `--pool`, `--bin-step`,
  `--active-bin`, `--snapshot-timestamp` sur la ligne de commande.
- `supply` est la `liquidity_supply` on-chain en Q64.64, pas un montant de
  token. Les valeurs u128 doivent etre des chaines JSON pour eviter la perte
  de precision JavaScript.
- `reserve_x` / `reserve_y` sont optionnels :
  - si `reserve > somme(bins)`, l'ecart devient un `offset` de frais initiaux
    non attribues, utilisable pour payer des claims precoces ;
  - si `reserve < somme(bins)`, un warning est emis et les bins font foi.
- `timestamp` est en **millisecondes UTC** (ou chaine ISO). Il doit etre
  inferieur ou egal au premier evenement. S'il est absent/0, la premiere bougie
  est celle du premier evenement.
- `active_bin` et `bin_step` sont obligatoires. Le couple doit etre
  representable en Q64.64 ; sinon `InitialStateError`.

### 2. Evenements normalises

Un objet JSON par ligne (JSONL), ou une liste JSON, ou un Parquet. Champs
communs :

| Champ | Type | Obligatoire | Sens |
|---|---|---|---|
| `timestamp` | int ms UTC / ISO | oui | horodatage de l'evenement |
| `type` | string | oui | `swap`, `add_liquidity`, `remove_liquidity`, `claim_fee`, `position_create`, `position_close`, `rebalance`, `limit_order_place`, `limit_order_cancel`, `initialize_bin_array`, `fee_parameter_update`, `pool_create` |
| `pool` | string | oui | adresse du pool (`lb_pair`) |
| `signature` | string | recommande | signature de transaction ; sert au tri/dedup |
| `slot` | uint64 | recommande | ordre intra-slot |
| `tx_index` | uint32 | recommande | ordre dans le bloc |
| `ix_path` | array<uint32> | recommande | chemin d'instruction (ordre exact) |
| `position` | string | add/remove/claim/create/close | adresse de position |
| `owner` | string | non | proprietaire (fallback `from`/`sender` pour add/remove/claim) |
| `lower_bin`, `upper_bin` | int32 | add/remove/create | range ; `width` accepte et converti en `upper` |
| `active_bin` | int32 | non | bin active apres l'evenement (add/remove/swap) |

Champs specifiques aux swaps :

| Champ | Type | Sens |
|---|---|---|
| `swap_for_y` | bool | `true` = X vendu contre Y (prix baisse) |
| `amount_in` | uint64 | montant **consomme** par le swap, frais inclus |
| `amount_out` | uint64 | montant recu par l'utilisateur, optionnel (verification) |
| `fee` | uint64 | frais totaux = LP + protocole + hote + limit order |
| `protocol_fee` | uint64 | part protocole incluse dans `fee` |
| `host_fee` | uint64 | part hote incluse dans `fee` (payee dehors) |
| `limit_order_fee` | uint64 | part limit order incluse dans `fee` (payee dehors) |
| `fee_on_input` | bool | `true` = frais preleves sur le token d'entree (`collect_fee_mode=0`), defaut `true` |
| `fee_rate` | int | taux en 1e-9 (DLMM `total_fee_rate`), utilise si `fee` absent |
| `fee_rate_bps` | int | taux en bps (×100000), alternative |
| `start_bin`, `end_bin` | int32 | bins actives avant/apres ; `end_bin` fait foi pour l'etat final |
| `amount_left` | uint64 | pour `swap2` : consomme = `amount_in - amount_left` |

Champs specifiques aux liquidites :

| Champ | Type | Sens |
|---|---|---|
| `amount_x`, `amount_y` | uint64 | totaux deposes/retires (positifs) |
| `shares` | u128 | total de parts emises/brulees (optionnel) |
| `bin_amounts` | `[[bin_id, dx, dy], ...]` | deltas exacts par bin, montants positifs. **Indispensable pour un add/remove exact.** |
| `bin_shares` | `[[bin_id, shares], ...]` | parts exactes brulees (remove) |
| `bin_remove_bps` | `[[bin_id, bps], ...]` | retrait par bin en bps de la position |
| `remove_bps` | int 0..10000 | retrait uniforme en bps |
| `shape` | `spot`/`curve`/`bidask` | fallback de repartition si `bin_amounts` absent |
| `fee_x`, `fee_y` | uint64 | claim : frais payes par token |

Exemple swap :

```json
{"timestamp":1793285760000,"slot":312345678,"tx_index":42,"ix_path":[3,1],
 "signature":"5g4...","pool":"5AF...","type":"swap",
 "position":null,"owner":"5zi...","start_bin":-4537,"end_bin":-4566,
 "swap_for_y":true,"amount_in":"1000000000","amount_out":"994000000",
 "fee":"3000000","protocol_fee":"300000","host_fee":"0",
 "limit_order_fee":"0","fee_on_input":true,"active_bin":-4566}
```

Exemple add exact :

```json
{"timestamp":1793285820000,"slot":312345700,"tx_index":3,"ix_path":[4],
 "signature":"3hN...","pool":"5AF...","type":"add_liquidity",
 "position":"71Q...","owner":"UPy...","lower_bin":-4540,"upper_bin":-4535,
 "amount_x":"2500000000","amount_y":"3500000000","active_bin":-4537,
 "bin_amounts":[[-4540,"0","1000000000"],[-4539,"0","1000000000"],
                [-4538,"0","1000000000"],[-4537,"500000000","500000000"],
                [-4536,"1000000000","0"],[-4535,"1000000000","0"]]}
```

Exemple remove par bps :

```json
{"timestamp":1793285940000,"slot":312345800,"tx_index":1,"ix_path":[5],
 "signature":"65L...","pool":"5AF...","type":"remove_liquidity",
 "position":"71Q...","lower_bin":-4540,"upper_bin":-4535,
 "bin_remove_bps":[[-4540,5000],[-4539,5000],[-4538,5000],
                   [-4537,5000],[-4536,5000],[-4535,5000]]}
```

Exemple claim :

```json
{"timestamp":1793285880000,"slot":312345750,"tx_index":7,"ix_path":[3],
 "signature":"2MH...","pool":"5AF...","type":"claim_fee",
 "position":"71Q...","owner":"UPy...","fee_x":"0","fee_y":"1000"}
```

Exemple position :

```json
{"timestamp":1793285700000,"slot":312345600,"tx_index":1,"ix_path":[1],
 "signature":"44h...","pool":"5AF...","type":"position_create",
 "position":"71Q...","owner":"UPy...","lower_bin":-4540,"upper_bin":-4535}
```

### 3. Ordre, dedup et unites

- Trier tous les evenements par `(timestamp, slot, tx_index, ix_path,
  signature, type)` avant application. Un `ix_path` correct est indispensable
  pour les instructions internes et les swaps multiples.
- `prepare_events` supprime les doublons exacts `(signature, ix_path, type,
  champs de montants/range)`. Les signatures vides ne sont pas dedupliquees.
- Timestamp canonique : **millisecondes UTC**. Une valeur entre 1e9 et 1e11 est
  refusee (elle ressemble a des secondes Unix). Utiliser une chaine ISO ou
  convertir en ms.
- Tous les montants sont en unites brutes des tokens. `fee_rate` est en 1e-9 ;
  `fee_rate_bps` est converti en 1e-9.
- Les lignes invalides sont ignorees par defaut et comptees dans
  `warnings.by_code` (`invalid_event`, `invalid_json_line`) : verifier le
  manifest avant d'utiliser les tables.

### 4. Mapping depuis les tables datastore.sh

Le decodeur doit produire les evenements ci-dessus. Correspondances utiles :

| Table datastore | Champs canoniques |
|---|---|
| `swap-event` | `ts`→timestamp, `lb_pair`→pool, `sig`→signature, `swap_for_y`, `start_bin_id`, `end_bin_id`, `amount_in`, `amount_out`, `fee`, `protocol_fee`, `host_fee` ; `fee_on_input` depuis `collect_fee_mode` du LbPair (0=true, 1=false) |
| `swap2-evt-event` | `fee = mm_fee + protocol_fee + limit_order_fee + host_fee`, `amount_in = amount_in - amount_left`, `fees_on_input`→`fee_on_input` |
| `add-liquidity-event` | `amounts`→`amount_x/amount_y`, `active_bin_id`→`active_bin` ; joindre `add-liquidity`/`add-liquidity-by-weight` sur `(sig, ix_path)` pour `bin_liquidity_dist` |
| `remove-liquidity-event` | `amounts`→totaux ; joindre `remove-liquidity` pour `bin_liquidity_removal` (`bps_to_remove`) → `bin_remove_bps` |
| `claim-fee-event` | `fee_x`, `fee_y`, `position`, `owner` |
| `position-create-event` + `initialize-position` | `owner`, `lower_bin_id`, `width` → `upper_bin` |
| `close-position` | `position` ; range/owner depuis l'etat de position ou `initialize-position` |
| `rebalance-liquidity` | **decomposer** en `remove_liquidity` + `add_liquidity` dans le meme ordre `ix_path` |
| `place-limit-order` / `close-limit-order` | optionnel ; `limit_order_place`/`limit_order_cancel` |

Points d'attention pour le decodeur :

- **`bin_liquidity_dist` de `add-liquidity-by-weight` contient des poids
  (`weight`), pas des montants.** Le reconstructeur refuse ces poids avec une
  erreur explicite : le decodeur doit les convertir en `bin_amounts` absolus
  (valeur par bin, conversion au prix de la bin), ou fournir un fallback
  `amount_x/amount_y` + `shape` (approximation).
- `bin_liquidity_removal` de `remove-liquidity` contient des `bps_to_remove`,
  pas des shares. Les emettre dans `bin_remove_bps`.
- `remove-liquidity-by-range` s'applique a une sous-range : emettre un
  `bin_remove_bps` par bin de `[from_bin_id, to_bin_id]`. Le champ
  `remove_bps` est uniforme sur toute la position et ne doit pas etre utilise
  pour un retrait partiel de range.
- `position-create-event` ne contient pas le range : joindre
  `initialize-position` (ou l'etat du compte Position) pour `lower_bin`/
  `upper_bin`.
- `add-liquidity-event` ne contient pas le range : joindre la position ou
  l'instruction.
- Un `swap-event` ne donne pas le mode de frais ; le decoder doit lire
  `collect_fee_mode` du LbPair et remplir `fee_on_input`.
- Ne pas oublier `protocol_fee` et `host_fee` : sinon tout le `fee` est traite
  comme frais LP.
- Les swaps exact-out ne sont pas reconstructibles en exact-in : les exclure
  ou les marquer non supportes.

## Tables Parquet

Quatre fichiers par run, ecrits avec `pyarrow` (compression `zstd` par defaut,
overwrite atomique via `.tmp`) :

- `pool_state_5m.parquet`
- `bin_state_5m.parquet`
- `liquidity_events.parquet`
- `positions.parquet`
- `manifest.json` (compteurs, warnings, invariants, schemas, fenetre)

### `pool_state_5m`

| Colonne | Type Arrow | Unite / sens |
|---|---|---|
| `timestamp` | timestamp[ms, UTC] | debut de bougie |
| `pool` | string | adresse du pool |
| `open` | double | prix Y/X de la bin active au debut (avant evenements) |
| `high` | double | max des prix de bins actives visitees + open/close |
| `low` | double | min des prix de bins actives visitees + open/close |
| `close` | double | prix Y/X de la bin active en fin de bougie |
| `volume` | uint64 | volume Y-equivalent, frais inclus, somme des volumes par bin |
| `fees` | uint64 | frais LP uniquement, Y-equivalent, somme des frais par bin |
| `active_bin` | int32 | bin active en fin de bougie |
| `reserve_x` | uint64 | coffre equivalent X en fin de bougie |
| `reserve_y` | uint64 | coffre equivalent Y en fin de bougie |
| `tvl` | double | `reserve_x * close_price + reserve_y` (Y brut) |
| `price` | double | `close` (alias explicite) |
| `bucket_end` | timestamp[ms, UTC] | fin reelle de la bougie (peut etre tronquee par `--end`) |
| `swap_count` | uint32 | nombre de swaps dans la bougie |
| `protocol_fees` | uint64 | frais protocole Y-equivalent gagnes dans la bougie |

Prix : `price` est le prix brut DLMM Y brut par X brut. Prix humain :
`price * 10**(decimals_x - decimals_y)`. TVL et volume sont en unites brutes
de Y, pas en USD.

### `bin_state_5m`

| Colonne | Type Arrow | Unite / sens |
|---|---|---|
| `timestamp` | timestamp[ms, UTC] | debut de bougie |
| `pool` | string | pool |
| `bin_id` | int32 | id de bin |
| `amount_x` | uint64 | montant X en fin de bougie |
| `amount_y` | uint64 | montant Y en fin de bougie |
| `supply` | decimal256(76,0) | parts de liquidite (u128) en fin de bougie |
| `volume_in_bin` | uint64 | volume Y-equivalent attribue a la bin dans la bougie |
| `fees_in_bin` | uint64 | frais LP Y-equivalent attribues a la bin |
| `is_active` | bool | bin active en fin de bougie |

Une ligne par bin present en fin de bougie, plus les bins touches par un
swap/add/remove dans la bougie. Les bins vides mais actifs sont inclus. Les bougies vides sont
remplies par report d'etat (`--no-fill-empty` pour desactiver).

### `liquidity_events`

| Colonne | Type Arrow | Unite / sens |
|---|---|---|
| `timestamp` | timestamp[ms, UTC] | timestamp de l'evenement |
| `pool` | string | pool |
| `position` | string nullable | adresse de position (ou synthetique) |
| `owner` | string nullable | proprietaire |
| `type` | string | `add_liquidity`, `remove_liquidity`, `claim_fee`, `position_create`, `position_close`, `rebalance`, `limit_order_place`, `limit_order_cancel` |
| `lower_bin` | int32 nullable | borne basse |
| `upper_bin` | int32 nullable | borne haute |
| `amount_x` | uint64 | montant X ajoute/retire (positif) |
| `amount_y` | uint64 | montant Y ajoute/retire (positif) |
| `shares` | decimal256(76,0) | parts emises/brulees |
| `fees` | uint64 | frais LP payes (claim), Y-equivalent |
| `fee_x` | uint64 | claim X brut |
| `fee_y` | uint64 | claim Y brut |
| `signature` | string | signature |
| `slot` | uint64 | slot |
| `active_bin` | int32 nullable | bin active apres l'evenement |

Tous les montants sont des **magnitudes positives** ; le sens est donne par
`type`. Un `position_close` peut contenir le retrait residuel automatique
(`autoremove_on_close`).

### `positions`

| Colonne | Type Arrow | Sens |
|---|---|---|
| `position` | string | adresse |
| `pool` | string | pool |
| `owner` | string nullable | proprietaire |
| `lower_bin` | int32 nullable | borne basse |
| `upper_bin` | int32 nullable | borne haute |
| `liquidity` | decimal256(76,0) | somme des shares par bin (etat final) |
| `opened_at` | timestamp[ms, UTC] | premier `position_create`, sinon premier evenement observe |
| `closed_at` | timestamp[ms, UTC] nullable | `position_close` |
| `n_bins` | uint32 | nombre de bins avec shares > 0 |
| `last_update` | timestamp[ms, UTC] | dernier evenement de la position |
| `status` | string | `open` / `closed` |
| `opened_at_estimated` | bool | `true` si `opened_at` est deduit d'un add/remove/claim |

`liquidity` est une quantite de parts (Q64.64), pas un montant de token. La
verite par bin est `bin_state_5m.supply`.

## Regles de reconstruction

### Swaps multi-bins

1. Le swap demarre a `start_bin` (ou la bin active courante) et va dans la
   direction `-1` si `swap_for_y`, `+1` sinon.
2. A chaque bin, la capacite de sortie est `amount_y` (X→Y) ou `amount_x`
   (Y→X). Le montant net necessaire pour vider la bin est
   `get_amount_in(capacity, price, ...)` (arrondi haut), et la sortie partielle
   est `get_amount_out(net, price, ...)` (arrondi bas), comme le programme.
3. Les bins sans liquidite sont sautes via une liste triee (`bisect`).
4. `end_bin` du decodeur fait foi pour la bin active finale ; un ecart avec le
   calcul produit un warning `swap_end_bin_mismatch`.
5. `amount_out` est une verification. En mode `out_policy=state` (defaut), les
   reserves calculées font foi. En mode `out_policy=event`, l'ecart est
   applique au dernier bin traverse (borne par sa capacite) pour reconcilier
   avec l'evenement ; documente comme mode de rattrapage.

Frais :

- `fee_on_input=true` : le net traite est `amount_in - fee` ; les frais sont
  repartis proportionnellement au net par bin (plus fort reste).
- `fee_on_input=false` : le net d'entree est `amount_in` ; les frais sont
  preleves sur la sortie et repartis proportionnellement a la sortie brute.
- `protocol_fee` et `host_fee + limit_order_fee` sont repartis avec des
  plafonds par bin ; les frais LP valent `fee - protocole - hote - limit`.
- La repartition **agregee** est exacte (somme des parts = `fee`). La
  repartition **par bin** est proportionnelle, pas le taux dynamique exact du
  programme par bin. Si un decodeur fournit un jour les frais par bin, une
  extension `bin_fees` est prevue comme point d'integration.

Parite : a frais agrege egal, les deltas `amount_x/amount_y` et la bin active
sont **identiques au moteur coeur** (`LbPool.swap`) sur des tests randomises
(15 swaps, plusieurs bin steps, fee-on-input ; + 200 swaps manuels en
developpement). Les frais LP en attente par position sont aussi identiques a
`Position.peek_pending_fees` sur les cas testes. Un scenario mixte de 30
swaps/adds (PoolParams bin_step=50, ranges aleatoires) a ete rejoue de bout en
bout : 0 ecart de bins/supply avec le coeur, 0 invariant viole.

### Ajouts de liquidite

- Si `bin_amounts` est fourni : application exacte par bin. Les shares sont
  calculees par la meme formule que `dlmm/position.py` (`mint_shares`) ;
  `bin_shares` peut les remplacer si le decodeur les connait.
- Sinon : fallback via le moteur coeur `Position.deposit` sur la range
  `[lower, upper]` avec la forme `spot`/`curve`/`bidask`. C'est une
  approximation si la distribution on-chain n'est pas une forme standard.
  `add_approx` et `add_underused` sont comptes.
- Un depot qui ne peut pas emettre de parts (montant trop petit) est applique
  comme donation et signale (`add_zero_shares`), au lieu de faire echouer tout
  le run.

### Retraits

Priorite des sources : `bin_shares` > `bin_remove_bps` > `bin_amounts` >
`remove_bps` > `shares` > `amount_x/amount_y` totaux.

- `bin_shares` : brulure exacte.
- `bin_remove_bps` : `shares * bps / 10000` par bin.
- `bin_amounts` : le nombre de parts est infere par
  `ceil(amount * supply / bin_amount)` sur le cote limitant, puis borne a la
  supply et a la position.
- `remove_bps` : fraction uniforme de toutes les parts de la position.
- `shares` : reparti sur les bins de la position.
- totaux `amount_x/amount_y` : fraction minimale des deux valeurs de position.

Les montants retires sont calcules pro-rata (`burn * amount / supply`), comme
le programme. Un bin dont la supply tombe a zero est retire ; la poussiere
d'arrondi part au protocole (`dust_to_protocol`, comme `LbPool.retire_bin`).

### Claims

- Les frais sont accumules par part dans `fee_per_share` et les checkpoints de
  position. `claim_fee` paie d'abord les frais LP non reclames globaux, puis
  l'offset initial de frais non attribues.
- Un claim ne touche jamais `bin.amount_x/y` : il retire des frais du coffre
  (reserves), pas du principal.
- Si le claim depasse les frais suivis (history manquante), le paiement est
  plafonne et `claim_exceeds_tracked_fees` / `claim_over_tracked` sont comptes.
- Les claims des positions initiales non observees peuvent etre payes depuis
  l'offset initial ; les frais non attribues restent sinon dans les reserves.

### Positions

- `position_create` enregistre owner/range/opened_at.
- `add/remove/claim` creent une position synthetique si elle n'a pas ete vue
  (`opened_at_estimated=true`).
- `position_close` marque `closed_at`. Si des parts restent, elles sont
  retirees automatiquement par defaut (le programme exige une position vide
  pour fermer) et `close_autoremove` est signale. `--no-autoremove-on-close`
  conserve les parts.

### Invariants

Verifies a chaque fin de bougie (`check_invariants`) :

- reserves X/Y >= 0 ;
- frais non reclames / protocole / offset >= 0 ;
- montants et supply de chaque bin >= 0 ;
- `tracked + unattributed == supply` ;
- identite des reserves ;
- `active_bin` dans `[-443636, 443636]` et prix Q64.64 representable ;
- somme des `volume_in_bin` = `volume` du pool ;
- somme des `fees_in_bin` = `fees` du pool.

Codes d'erreur durs : `negative_reserve_x/y`, `negative_bin_amount`,
`negative_supply`, `supply_mismatch`, `reserve_identity`,
`active_bin_out_of_bounds`, `active_bin_price_unrepresentable`,
`volume_sum_mismatch`, `fee_sum_mismatch`.

Codes de warning (non bloquants) : `swap_out_mismatch`,
`swap_unconsumed_input`, `swap_start_bin_mismatch`, `swap_end_bin_mismatch`,
`swap_missing_fee`, `swap_fee_to_protocol_no_supply`, `add_approx`,
`add_underused`, `add_zero_shares`, `remove_amount_mismatch`,
`claim_exceeds_tracked_fees`, `claim_exceeds_position_pending`,
`limit_order_ignored`, `rebalance_unsupported`, `duplicate_event`,
`initial_reserve_below_bins`, `supply_below_q64`, `dust_to_protocol`.

`--strict` leve `InvariantError` a la premiere violation dure.

## Regles d'agregation 5 minutes

- Bougie `[start, start + freq)` ; un evenement a `start + freq` appartient a la
  bougie suivante.
- `open` = prix de la bin active au debut, avant les evenements de la bougie.
- `high`/`low` = min/max des prix des bins actives visitees par les swaps
  pendant la bougie, plus `open` et `close`. Le prix DLMM est constant dans une
  bin : le high/low est un high/low de bins, pas un high/low intra-bin.
- `close` = prix de la bin active en fin de bougie.
- `volume` = volume Y-equivalent des swaps, frais inclus. Pour X→Y, chaque
  montant brut X est converti au prix de sa bin ; pour Y→X, le montant est deja
  en Y. La somme des `volume_in_bin` est exactement `volume`.
- `fees` = part LP uniquement, Y-equivalent au prix de la bin ; la somme des
  `fees_in_bin` est exactement `fees`. Protocole, hote et limit order sont
  exclus (le protocole est dans `protocol_fees`).
- `reserve_x/y` = principal des bins + frais LP non reclames + frais protocole
  non retires + offset initial, en fin de bougie.
- `active_bin` = bin active en fin de bougie ; `is_active` est vrai pour une
  seule bin par pool/bougie.
- `tvl` = `reserve_x * close_price + reserve_y` (Y brut).
- Les bougies sans evenement sont emises avec volume/frais nuls et l'etat
  porte (`--no-fill-empty` pour ne garder que les bougies avec evenements ; la
  premiere et la derniere sont toujours emises).
- `bucket_end` est la fin reelle ; la derniere bougie peut etre tronquee par
  `--end` (exclusif).

## Commandes

### Tests

```bash
# pytest n'est pas installe dans le venv mg2 ; pytest systeme est utilise via PYTHONPATH.
PYTHONPATH=/home/legrandmonarqque/.local/lib/python3.12/site-packages \
  /home/legrandmonarqque/mg2/bin/python -m pytest tests/test_indexer_state.py -q

# Alternative sans pytest (les tests sont des unittest) :
/home/legrandmonarqque/mg2/bin/python -m unittest tests.test_indexer_state -q

# Ou avec le python systeme (pytest + pyarrow deja installes) :
/usr/bin/python3 -m pytest tests/test_indexer_state.py -q
```

Resultat : **53 tests, 5 subtests — OK**. Suite complete du workspace :
**108 tests, 420 subtests — OK**.

### Construction des tables

```bash
/home/legrandmonarqque/mg2/bin/python scripts/indexer/build_tables.py \
  --initial-bins /home/legrandmonarqque/meteora-lp-transformer/runs/gta6_bins.json \
  --pool 5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv \
  --bin-step 20 \
  --active-bin -4537 \
  --snapshot-timestamp 2026-10-29T14:55:00Z \
  --events runs_agent/gta6_events.jsonl \
  --out-dir runs_agent/gta6_tables \
  --start 2026-10-29T14:55:00Z \
  --end 2026-11-18T20:05:00Z
```

Avec un snapshot riche :

```bash
/home/legrandmonarqque/mg2/bin/python scripts/indexer/build_tables.py \
  --initial-state runs_agent/gta6_initial.json \
  --events runs_agent/gta6_events.jsonl \
  --out-dir runs_agent/gta6_tables \
  --start 2026-10-29T14:55:00Z \
  --end 2026-11-18T20:05:00Z \
  --strict
```

Options utiles : `--no-fill-empty`, `--no-dedupe`, `--out-policy event`,
`--apply-limit-orders`, `--no-autoremove-on-close`, `--compression`,
`--row-group-size`, `--limit-events` (debug), `--quiet`.

### API Python

```python
from meteora_lp.indexer.reconstruct import (
    load_initial_state, load_events, StateEngine,
)
from meteora_lp.indexer.aggregate import write_reconstruction

initial = load_initial_state("runs_agent/gta6_initial.json")
events = load_events("runs_agent/gta6_events.jsonl", pool=initial.pool)
engine = StateEngine(initial, out_policy="state", strict=True)
manifest = write_reconstruction(
    engine, events, "runs_agent/gta6_tables",
    start_ts="2026-10-29T14:55:00Z",
    end_ts="2026-11-18T20:05:00Z",
)
```

## Tests et validation

- Swaps single-bin, multi-bins, fee-on-input, fee-on-output, traversee de bins
  vides, `end_bin` autoritaire, input non consomme.
- Parite randomisee avec `LbPool.swap` sur les montants de bins et la bin
  active ; parite `Position.deposit` / `withdraw_all` sur supply et montants.
- Add exact, add fallback Spot/Curve/BidAsk, remove par shares/bps/amounts,
  retrait inconnu via supply non attribuee, close avec auto-retrait.
- Claims, overclaim, offset initial, positions lifecycle.
- Invariants : mauvais bin actif, prix non representable, supply incoherente.
- Agregation : frontieres de bougies, OHLC, bougies vides, warmup,
  `fill_empty=false`, dedup, filtrage multi-pool.
- Parquet : schemas requis, types, roundtrip, tables vides, CLI complet.
- Smoke test snapshot reel GTA6 : 1 758 bins, 1 jour (289 bougies) =
  508 062 lignes `bin_state_5m`, ~1 s en zstd sur la machine de dev.

## Limites et cas non geres

1. **Frais par bin non dynamiques.** Le total par swap est exact ; la
   repartition par bin est proportionnelle au net (ou a la sortie), pas le taux
   dynamique exact de chaque bin. Pour un dataset d'entrainement, cela reste
   une approximation documentee. Une extension `bin_fees` est le point
   d'integration si le decodeur peut fournir les frais par bin.
2. **Limit orders.** Ignores par defaut (`limit_order_ignored`). Avec
   `--apply-limit-orders`, ils sont traites comme de la liquidite normale dans
   une position synthetique `limit:...` : approximation, car un limit order
   n'est pas une position standard (retrait/claim differents).
3. **Rebalance.** `rebalance_liquidity` doit etre decompose par le decodeur en
   `remove_liquidity` + `add_liquidity`. Un evenement brut produit une ligne
   `rebalance` a zero et un warning, pas de mise a jour d'etat.
4. **Swaps exact-out.** Non supportes : sans `amount_in`, l'evenement est
   ignore (`exact_out_unsupported`). Le schema `swap-exact-out` doit etre
   exclu ou converti par le decodeur.
5. **Distributions par poids.** `bin_liquidity_dist` avec `weight` est refuse :
   le decodeur doit produire des `bin_amounts` absolus. Le fallback
   `shape=spot/curve/bidask` est une approximation.
6. **Gaps et snapshot decale.** Si des evenements manquent ou si le snapshot
   n'est pas au debut de la fenetre, les swaps peuvent avoir un `amount_out`
   different du calcul (`swap_out_mismatch`), un input non consomme, ou un
   `start_bin` different. `out_policy=event` permet de reconcilier la sortie
   au prix d'une coherence prix/bin approximative. Les reserves ne sont jamais
   negatives : les débits sont plafonnes par la capacite des bins.
7. **Positions initiales inconnues.** Le snapshot ne contient pas les comptes
   Position. Les parts initiales sont dans `unattributed` ; les claims des
   positions anciennes sont payes depuis les frais globaux / l'offset initial
   quand c'est possible. La table `positions` ne contient que les positions
   observees dans les evenements. Les frais des parts non attribuees ne sont
   jamais reclames par une position connue.
8. **Retrait de frais protocole / rewards.** `withdraw_protocol_fee` et
   `claim_reward` ne sont pas modelises. Si le protocole retire ses frais,
   `reserve_x/y` surestime le coffre. Les rewards sont des tokens separes et
   n'affectent pas X/Y.
9. **Frais hote / limit order.** Consideres payes immediatement et exclus des
   reserves. Si le programme les laisse dans un vault intermediaire, les
   reserves sont sous-estimees.
10. **Token-2022 / transfer fees / rebasing.** Non modelises : les montants
    sont ceux des evenements, sans frais de transfert ni rebase.
11. **Reorgs / finalite.** Dedup exact seulement ; pas de gestion de reorg,
    de rollback ou de signatures remplacees.
12. **Multi-pool.** Un `StateEngine` = un pool. Lancer le script une fois par
    pool ; le filtre `--pool` retire les autres evenements.
13. **Prix / TVL.** `price` est un prix brut Y/X et `tvl`/`volume`/`fees` sont
    en unites brutes de Y. Aucune conversion USD n'est faite (pas de prix
    quote USD dans les evenements). Les decimals sont dans le snapshot mais ne
    servent qu'a la conversion humaine documentee.
14. **Snapshot en milieu de bougie.** Si le snapshot n'est pas aligne sur 5 min,
    la premiere bougie est celle de `floor(timestamp)` et son `open` est le
    prix du snapshot (le debut exact de la bougie n'est pas connu).
15. **Taille de sortie.** Une ligne par bin et par bougie : ~1 758 bins x 288
    bougies/jour pour GTA6. Utiliser `--no-fill-empty` pour reduire les
    bougies sans activite.
16. **Types.** `amount_*`, `reserve_*`, `volume`, `fees` sont `uint64` ;
    `supply`, `shares`, `liquidity` sont `decimal256(76,0)` pour couvrir u128.
    Un depassement u64 leve `SerializationError` plutot que de tronquer.
17. **Largeur de position.** Le fallback d'ajout est limite a 70 bins
    (`MAX_BIN_WIDTH`) ; les `bin_amounts` exacts peuvent couvrir plus de bins.
18. **Prix non representable.** Un `bin_step`/`bin_id` dont le prix Q64.64
    deborde est rejete au chargement (`InitialStateError`). Verifier le
    `bin_step` du pool (GTA6 = 20, pas 100).
19. **Mode de frais.** `fee_on_input` vaut `true` par defaut. Pour un pool
    `collect_fee_mode=1`, le decodeur doit le mettre a `false`, sinon les
    frais sont attribues au mauvais token.
20. **Claims vs frais gagnes.** `pool_state_5m.fees` mesure les frais gagnes
    dans la bougie, pas les claims. Les claims sont dans `liquidity_events` et
    font baisser `reserve_x/y`.

## Integration

1. Copier `meteora_lp/indexer/reconstruct.py` et
   `meteora_lp/indexer/aggregate.py` dans `meteora_lp/indexer/` du projet
   (le projet a deja `meteora_lp/indexer/__init__.py`).
2. Copier `scripts/indexer/build_tables.py` dans `scripts/indexer/`.
3. Copier `tests/test_indexer_state.py` dans `tests/`.
4. Le decodeur doit produire les evenements canoniques ci-dessus (JSONL ou
   Parquet). Interface minimale par type :
   - swap : `timestamp,type,pool,swap_for_y,amount_in,fee,protocol_fee,
     fee_on_input,start_bin,end_bin` (+ `host_fee`/`limit_order_fee` si
     connus) ;
   - add : `position,lower_bin,upper_bin,bin_amounts` (ou totaux + shape) ;
   - remove : `position` + `bin_shares` / `bin_remove_bps` / `bin_amounts` /
     `amount_x,y` ;
   - claim : `position,fee_x,fee_y` ;
   - create/close : `position,owner,lower_bin,upper_bin`.
5. Construire un snapshot initial par pool au debut de la fenetre
   (LbPair + BinArray + Position accounts), puis lancer `build_tables.py`.
6. Verifier `manifest.json` : `invariants.total == 0` et examiner
   `warnings.by_code` (`swap_out_mismatch`, `add_approx`,
   `claim_exceeds_tracked_fees`, etc.).

Aucune modification des fichiers coeur n'est necessaire. Le seul point
d'integration optionnel serait d'ajouter `bin_fees` au schema d'evenement si le
decodeur peut fournir les frais exacts par bin.

Dependance : `pyarrow` (teste avec 26.0.1) est requis pour les sorties Parquet ;
il est present dans l'environnement mg2. L'ajouter aux dependances du projet
lors de l'integration (le `pyproject.toml` n'a pas ete modifie ici).
