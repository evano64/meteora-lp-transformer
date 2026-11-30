# Rapport `indexer_decode`

## Resume

Decodeur DLMM Meteora pilote par l'IDL Anchor, avec :

- decodage Borsh generique des instructions et de leurs arguments (types
  imbriques, `option`, `vec`, arrays, enums) ;
- decodage des events Anchor emis par CPI (`emit_cpi!`) et des logs
  `Program data:` ;
- decodage des instructions top-level **et** internes (CPI), avec resolution
  des comptes optionnels absents et des `remaining accounts` ;
- fusion event + instruction : les montants reels viennent de l'event, le
  range de bins et les args viennent de l'instruction ;
- deduplication des events legacy/recents (`Swap` + `Swap2Evt` pour un meme
  swap, `ClaimFee` + `ClaimFee2`, `ClaimReward` + `ClaimReward2`) ;
- schema d'evenements stable en JSONL/CSV/JSON ;
- decodage separe des comptes bytemuck `BinArray`, `PositionV2`, `LbPair`
  (utile pour l'etat initial et les snapshots).

Validation faite sur deux transactions mainnet reelles (swap et
rebalance/add/close) et sur un compte `BinArray` reel : 70/70 prix de bins
redecodes identiques a la formule du moteur.

## Fichiers

| Fichier | Role |
|---|---|
| `meteora_lp/indexer/decode.py` | decodeur, normalisation, fusion, schema |
| `scripts/indexer/decode_transactions.py` | CLI JSON/JSONL -> JSONL/JSON/CSV |
| `tests/test_indexer_decode.py` | 19 tests : IDL synthetique, inner ix, events CPI, logs, comptes, erreurs, fixtures reelles |
| `AGENT_REPORT.md` | ce rapport |
| `runs_agent/fixtures/real_swap_tx.json` | fixture mainnet reelle : swap route (Swap + Swap2Evt) |
| `runs_agent/fixtures/real_rebalance_add_tx.json` | fixture mainnet reelle : rebalance + close + init + add |

Aucun fichier coeur n'a ete modifie.

Note packaging : `meteora_lp/indexer/` est un **namespace package** (pas de
`__init__.py`, pour respecter le perimetre). `from meteora_lp.indexer.decode
import IdlDecoder` fonctionne tel quel. Si le coordinateur veut un package
classique, ajouter `meteora_lp/indexer/__init__.py` (vide ou avec les exports).

## Schema d'evenements

Chaque evenement contient **toujours** les champs du schema principal, meme si
la valeur est `None`. Les champs additionnels sont aussi toujours presents.

### Champs principaux

| Champ | Type | Sens |
|---|---|---|
| `event_type` | `str` | type normalise (`swap`, `add_liquidity`, ...) |
| `signature` | `str` | premiere signature de la transaction |
| `slot` | `int` | slot Solana |
| `block_time` | `int \| None` | timestamp Unix de la transaction |
| `pool` | `str \| None` | `lb_pair` |
| `position` | `str \| None` | compte position DLMM |
| `owner` | `str \| None` | owner de la position, ou `from`/`user`/`sender` |
| `bin_id` | `int \| None` | bin unique (`go_to_bin`, `composition_fee`, limit order) |
| `bin_start` | `int \| None` | debut de plage (swap : `start_bin_id`) |
| `bin_end` | `int \| None` | fin de plage (swap : `end_bin_id`) |
| `amount_x` | `int \| None` | montant token X (unites brutes) |
| `amount_y` | `int \| None` | montant token Y (unites brutes) |
| `amount_in` | `int \| None` | montant utilisateur en entree (swap) |
| `amount_out` | `int \| None` | montant utilisateur en sortie (swap) |
| `fee` | `int \| None` | frais totaux de trading (part LP/ordre + protocole) |
| `protocol_fee` | `int \| None` | part protocole, sous-ensemble de `fee` |
| `active_bin_after` | `int \| None` | bin active apres l'operation |
| `lower_bin` | `int \| None` | borne basse de la position / plage affectee |
| `upper_bin` | `int \| None` | borne haute de la position / plage affectee |
| `liquidity_delta` | `int \| None` | **toujours `None`** aujourd'hui, cf. limites |
| `raw` | `dict` | payload event et/ou instruction (cf. ci-dessous) |

Semantique de `bin_start`/`bin_end` selon le type :

- `swap` : bins de debut et de fin traverses ; `bin_end` = bin active apres.
- `add_liquidity` / `remove_liquidity` : plage de bins affectee (quand
  l'instruction ou l'event la donne).
- `rebalance` : **ancienne** plage (`old_min_id` / `old_max_id`) ; les nouvelles
  bornes sont dans `lower_bin`/`upper_bin` et `new_lower_bin`/`new_upper_bin`.
- `bin_array_init` : `index * 70` a `index * 70 + 69`.
- `go_to_bin` : `from_bin_id` / `to_bin_id`.
- limit orders : min/max des bins de l'ordre.

### Champs additionnels

| Champ | Sens |
|---|---|
| `swap_for_y`, `fee_bps`, `host_fee`, `amount_left` | details swap (`host_fee` est un sous-ensemble de `protocol_fee`) |
| `reward_index`, `reward_amount` | rewards ; le montant est dans le mint de reward, pas en X/Y |
| `width` | largeur d'une position (`upper - lower + 1`) |
| `bin_array`, `bin_array_index` | compte et index de `initialize_bin_array` |
| `limit_order` | compte `LimitOrder` |
| `amount_x_withdrawn`, `amount_y_withdrawn` | rebalance : retraits bruts |
| `amount_x_added`, `amount_y_added` | rebalance : depots bruts |
| `fee_x`, `fee_y` | rebalance : frais recoltes, en unites X et Y separees |
| `protocol_fee_x`, `protocol_fee_y` | `CompositionFee` : part protocole X/Y |
| `old_lower_bin`, `old_upper_bin` | rebalance : ancienne plage |
| `new_lower_bin`, `new_upper_bin` | rebalance : nouvelle plage |
| `instruction_name` | nom IDL de l'instruction fusionnee (`swap2`, `add_liquidity2`, ...) |
| `event_name` | nom(s) d'event fusionnes, joints par `+` (`Swap+Swap2Evt`) |
| `source` | `instruction`, `event`, `log`, `event+instruction` (un log fusionne avec une instruction prend `event+instruction` ; `raw.event.source` vaut alors `log`) |
| `ix_path` | `[top_index]` ou `[top_index, inner_index]` |
| `log_index` | index du log `Program data:` (si source log) |

### `raw`

Le decodeur conserve le detail :

```json
{
  "event": {
    "source": "event_cpi" | "log",
    "name": "Swap2Evt",
    "ix_path": [0, 5],
    "parent_path": [0, 4],
    "fields": {"lb_pair": "...", "amount_in": 123, "...": "..."},
    "accounts": ["..."],
    "trailing_bytes": 0
  },
  "instruction": {
    "source": "instruction",
    "name": "swap2",
    "ix_path": [0, 4],
    "parent_path": [0],
    "stack_height": 2,
    "args": {"amount_in": 123, "min_amount_out": 0, "remaining_accounts_info": {"slices": []}},
    "accounts": {"lb_pair": "...", "bin_array_bitmap_extension": null, "...": "..."},
    "remaining_accounts": ["..."],
    "trailing_bytes": 0
  },
  "related_events": [],
  "event_context_filled": ["pool", "position"]
}
```

Selon la source, `raw["event"]` ou `raw["instruction"]` peut etre absent.
`raw["instruction"]["accounts"]` contient `None` pour un compte optionnel
absent (placeholder = adresse du programme, ou omission). Pour `add_liquidity`,
la distribution par bin complete est dans
`raw["instruction"]["args"]["liquidity_parameter"]["bin_liquidity_dist"]`.

## Types d'evenements produits

- Liquidite : `add_liquidity`, `remove_liquidity`, `rebalance`,
  `composition_fee`
- Swaps : `swap`
- Frais/rewards : `claim_fee`, `claim_reward`, `reward_fund`, `reward_init`,
  `reward_withdraw`, `reward_update`, `fee_update`
- Positions : `position_create`, `position_close`, `position_resize`,
  `position_operator_update`, `position_lock_update`,
  `position_permission_update`
- Bins/oracle : `bin_array_init`, `bin_array_close`, `bin_array_bitmap_init`,
  `go_to_bin`, `oracle_update`
- Pools : `pool_create`, `pool_status_update`, `pool_config_update`,
  `fee_parameter_update`
- Limit orders : `place_limit_order`, `cancel_limit_order`,
  `close_limit_order`
- Protocole : `withdraw_protocol_fee`, `zap_protocol_fee`

## Sources, fusion et deduplication

Ordre de priorite :

1. **Event CPI** : le programme DLMM s'appelle lui-meme avec un compte
   `event_authority`. Les donnees commencent par le tag `emit_cpi!`
   `e445a52e51cb9a1d` puis le discriminator d'event.
2. **Instruction** : args Borsh + comptes. Fournit le range, les args de
   distribution, les comptes optionnels, etc.
3. **Logs `Program data:`** : utilises quand il n'y a pas d'event CPI ou
   d'instruction exploitable. La pile d'invocation est suivie pour attribuer
   le log au bon programme.

Fusion :

- un event est apparie a l'instruction parente via `stackHeight`/`parent_path`
  (CPI), puis, en secours, par `(top_index, event_type)` ;
- les champs non nuls de l'instruction completent l'event (range, args,
  `instruction_name`) ;
- si l'instruction et l'event donnent un montant, **l'event gagne** (montant
  reel execute ; l'instruction contient souvent le montant demande) ;
- les events legacy/recents sont dedupliques par famille + empreinte
  (pool, position, owner, montants, reward index). Le payload des deux events
  est conserve dans `raw["related_events"]` ;
- un event log identique a un event CPI est supprime (le CPI est prioritaire) ;
- pour un event sans pool/position/owner (ex. `CompositionFee`,
  `PositionClose`), le contexte est complete si **une seule** valeur unique
  existe parmi les instructions du meme top-level. Sinon le champ reste
  `None` (pas d'invention).

## Hypotheses

1. **`active_bin_after` d'un swap = `end_bin_id`** de l'event : la derniere bin
   traverse est la bin active apres le swap.
2. **`fee`** est le frais total de trading. Pour `Swap`, on prend `fee`. Pour
   `Swap2Evt`, on calcule `mm_fee + limit_order_fee + protocol_fee`.
   Verification sur le swap mainnet :
   `3 363 912 + 0 + 373 768 = 3 737 680`, exactement `Swap.fee`.
   `host_fee` est un sous-ensemble de `protocol_fee` (non rajoute).
3. **Comptes optionnels** : Anchor peut utiliser l'adresse du programme comme
   placeholder, ou omettre le compte (surtout en fin de liste). Les deux sont
   geres. Les `remaining accounts` sont ajoutes apres les comptes declares.
4. **Transactions versionnees** : `accountKeys` statiques + `loadedAddresses`
   writable/readonly. Les `accountKeys` peuvent etre des strings ou des objets
   `{"pubkey": ...}`.
5. **Transactions echouees** : ignorees par defaut (`meta.err != null`) car
   aucun effet d'etat. `include_failed=True` permet de les inspecter.
6. **Inner instructions** : le RPC les fournit aplaties par top-level avec
   `stackHeight`. Le parent est reconstruit par pile ; l'ordre `ix_path` est
   stable. Si `stackHeight` manque, toutes les inner sont traitees au niveau 2
   et la fusion retombe sur `(top_index, event_type)`.
7. **`initialize_position`** : `upper_bin = lower_bin_id + width - 1`
   (convention DLMM, `width` = nombre de bins).
8. **`initialize_bin_array`** : l'index couvre
   `[index*70, index*70+69]` (valable aussi pour les index negatifs).
9. **Fusion logs** : un log n'a pas d'index d'instruction. Il est rattache au
   top-level courant, puis fusionne par `(top_index, event_type)` ; en cas de
   plusieurs events identiques dans le meme top-level, l'appariement est FIFO
   (limite rare, documentee).
10. **`add_liquidity`** : `amount_x`/`amount_y` normalises viennent de l'event
    quand il existe ; les montants demandes restent dans
    `raw["instruction"]["args"]`.
11. **`rebalance` instruction-only** : `active_bin_after` vaut
    `params.active_id`, c'est-a-dire la valeur fournie par l'appelant, pas une
    observation post-transaction. L'event `Rebalancing` (qui contient
    `active_bin_id` execute) est prioritaire quand il existe.

## Limites et champs non decodables

- **`liquidity_delta` reste `None`** : ni les events ni les instructions ne
  contiennent un delta de liquidite absolu. `add_liquidity` donne des
  pourcentages de distribution (`distribution_x/y`) et des montants ; un
  retrait donne des `bps_to_remove`. Calculer le delta par bin exige la
  formule DLMM et l'etat de la bin active. Le module laisse donc ce champ
  reserve ; le reconstructeur doit le calculer depuis `raw` ou depuis les
  comptes `BinArray`/`PositionV2` avant/apres.
- **`remove_all_liquidity`** : l'instruction n'a aucun argument. L'event
  `RemoveLiquidity` donne les montants et la bin active, mais pas le range.
  Sans compte `PositionV2`, `lower_bin`/`upper_bin` restent `None`.
- **`close_position2`** : l'instruction ne contient ni `lb_pair` ni range.
  Le pool n'est rempli que si le contexte du top-level est unique ; sinon
  `pool=None`.
- **`claim_reward`** : le montant est dans le mint de reward, pas en X/Y. Il
  est expose dans `reward_amount`, pas dans `amount_out`.
- **Swaps instruction-only** : `amount_in`/`amount_out` proviennent des args.
  Pour `swap_exact_out`, `amount_out` est le montant demande et
  `max_in_amount` n'est qu'un plafond ; sans event, le montant reel n'est pas
  connu. L'event est necessaire pour un PnL exact.
- **`rebalance`** : `amount_x`/`amount_y` valent les **depots** (`x_added`,
  `y_added`) ; les retraits sont dans `amount_x_withdrawn` /
  `amount_y_withdrawn`. `fee_x`/`fee_y` sont des unites differentes, donc
  `fee` reste `None` (on n'additionne pas X et Y).
- **`composition_fee`** : frais en X et Y separes ; `fee` reste `None`,
  `amount_x`/`amount_y` contiennent les frais, `protocol_fee_x/y` la part
  protocole.
- **Decimals / mints** : les montants sont en unites brutes. Aucune resolution
  des decimals, des mints ou des prix USD. Le module ne fait pas d'appel RPC.
- **Etat des comptes** : la transaction ne contient pas les comptes. Utiliser
  `decode_account_data("BinArray"|"PositionV2"|"LbPair", data)` avec des
  comptes RPC/snapshot. Les comptes `PositionV2` font 8 120 octets,
  `BinArray` 10 136 octets (8 octets de discriminator inclus). Passer
  `has_discriminator=False` si les octets commencent directement au struct.
- **Limit orders** : normalisation partielle (pool, owner, compte, bins,
  montants cote ask/bid, active bin). Pas d'etat par bin ni de part de frais
  limite.
- **Logs sans contexte d'invocation** : si l'archive a supprime les lignes
  `Program <id> invoke [...]` / `success`, les `Program data:` ne sont pas
  attribues (on refuse de deviner le programme emetteur). Il faut alors les
  instructions ou redecoder les logs avec le contexte complet.
- **Events inconnus / instructions inconnues** : discriminator inconnu ->
  warning et aucun event, jamais d'exception sur une transaction. Les bytes
  de fin non consommes sont toleres (`trailing_bytes`) pour les versions
  futures de l'IDL.
- **Plusieurs pools dans un meme top-level** : le remplissage de contexte
  (`pool`/`position`/`owner`) n'a lieu que si la valeur est unique. Sinon les
  champs restent `None` ; les events eux-memes contiennent en general le pool.
- **Pas de backfill** : ce module ne recupere pas les signatures ni les
  transactions ; il decode ce que `indexer_source`/`indexer_rpc` fournissent.

## Tests et resultats

Commande demandee :

```bash
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_indexer_decode.py -q
```

Resultat :

```text
19 passed in 0.09s
```

Suite complete du workspace :

```text
74 passed, 415 subtests passed in 3.28s
```

Couverture des tests :

- encodage/decodage Borsh : `u8/u16/u32/u64/u128/i32`, `bool`, `option`, `vec`,
  arrays, enums, types imbriques ;
- `add_liquidity2`, `remove_liquidity`, `rebalance_liquidity`,
  `add_liquidity_by_strategy` ;
- swap top-level avec `Swap` + `Swap2Evt` : dedup, fusion, `fee` total,
  `active_bin_after`, args et comptes ;
- swap inner sans event : fallback instruction ;
- `add_liquidity2` avec compte optionnel **omis** (pas juste placeholder) :
  verification que les comptes suivants ne sont pas decales ;
- `remove_liquidity_by_range`, `claim_fee2`, `claim_reward2` ;
- `initialize_position2` + `PositionCreate`, `close_position` +
  `PositionClose`, `go_to_a_bin` avec 3 optionnels omis,
  `initialize_bin_array` ;
- log `Program data:` seul (sans instruction DLMM), fusion log + instruction,
  et rejet d'un faux event DLMM emis par un routeur ;
- transaction echouee, discriminator inconnu, donnees tronquees ;
- transaction versionnee avec `loadedAddresses` et `accountKeys` en objets ;
- compte `BinArray` synthetique : layout C, offsets, bins, discriminator ;
- deux fixtures mainnet reelles et le CLI.

### Validation mainnet

Swap reel (`runs_agent/fixtures/real_swap_tx.json`, pool GTA6-SOL) :

```text
event_type=swap, event_name=Swap+Swap2Evt, source=event+instruction
amount_in=922184418, amount_out=24263
fee=3737680, protocol_fee=373768
bin_start=-5276, bin_end=-5276, active_bin_after=-5276
ix_path=[0,4]
```

Le programme a emis a la fois `Swap` et `Swap2Evt` ; le decodeur produit un
seul swap, avec `mm_fee` + `protocol_fee` = `Swap.fee`.

Rebalance/add/close reel (`runs_agent/fixtures/real_rebalance_add_tx.json`) :
5 events produits, dont :

```text
rebalance:       withdrawn_y=419629105, fee_x=1392443152, active=-5265
add_liquidity:   amount_x=1392443152, amount_y=420436703, range=[-5266,-5265]
position_create: lower=-5266, upper=-5265, width=2
position_close:  position=2TLdr1jq..., owner=Eyn637kA...
composition_fee: pool/position completes par contexte
```

Verification manuelle complementaire : un `BinArray` mainnet de 10 136 octets
decode avec `decode_account_data` donne l'index `-76`, le bon `lb_pair`, et
70/70 prix de bins identiques a `price_from_id(bin_id, bin_step=20)`. Un
`PositionV2` mainnet de 8 120 octets a aussi ete decode (owner, range,
liquidity shares, champs de claim).

## Commandes

```bash
# Tests
/home/legrandmonarqque/mg2/bin/python -m pytest tests/test_indexer_decode.py -q

# Decoder un fichier JSON/JSONL ou un repertoire
/home/legrandmonarqque/mg2/bin/python scripts/indexer/decode_transactions.py \
  runs_agent/fixtures/real_swap_tx.json -o runs_agent/events.jsonl

# CSV sans le champ raw
/home/legrandmonarqque/mg2/bin/python scripts/indexer/decode_transactions.py \
  runs_agent/fixtures/ --format csv --no-raw -o runs_agent/events.csv

# Filtrer les types et lire stdin
cat tx.jsonl | /home/legrandmonarqque/mg2/bin/python scripts/indexer/decode_transactions.py \
  - --event-types swap,add_liquidity
```

Le CLI affiche sur `stderr` :

```text
transactions=2 decoded=2 failed_skipped=0 events=6 written=6 warnings=0
event_types: add_liquidity=1, composition_fee=1, position_close=1, position_create=1, rebalance=1, swap=1
```

## Integration dans le coeur

1. Copier `meteora_lp/indexer/decode.py`. Le module n'a aucune dependance
   externe (stdlib uniquement).
2. Optionnel : creer `meteora_lp/indexer/__init__.py` pour un package classique.
3. Copier `scripts/indexer/decode_transactions.py`.
4. Copier `tests/test_indexer_decode.py` et, si souhaites, les deux fixtures
   `runs_agent/fixtures/*.json` (les tests reels sont `skip` si absents).
5. API :

```python
from meteora_lp.indexer.decode import IdlDecoder

decoder = IdlDecoder()  # vendor/dlmm-sdk/idls/dlmm.json par defaut
events = decoder.decode_transaction(tx_json)          # list[dict]
report = decoder.decode_transaction_detailed(tx_json) # events + warnings + compteurs
```

6. Pour un DataFrame : `pd.DataFrame(events)` ; les colonnes stables sont
   `EVENT_COLUMNS` (`EVENT_SCHEMA_FIELDS` + `EVENT_EXTRA_FIELDS`). Pour Parquet,
   ecrire le JSONL puis `pyarrow.json.read_json` ou `pyarrow.Table.from_pylist`.
7. Pour `indexer_state`/`reconstruct` :
   - utiliser `event_type`, `pool`, `position`, `amount_x/y`, `open/close`,
     `lower/upper` ;
   - pour la distribution par bin d'un `add_liquidity`, lire
     `raw["instruction"]["args"]["liquidity_parameter"]["bin_liquidity_dist"]`
     (ou `strategy_parameters.min_bin_id/max_bin_id` pour les strategies,
     `parameter.bins` pour `add_liquidity_one_side_precise`) ;
   - pour un `remove_liquidity`, lire
     `raw["instruction"]["args"]["bin_liquidity_removal"]` ; pour
     `remove_liquidity_by_range`, `bps_to_remove` est dans
     `raw["instruction"]["details"]["bps_to_remove"]` ;
   - ne pas utiliser `liquidity_delta` (toujours `None`) : le calculer depuis
     l'etat `BinArray` et les args ;
   - utiliser `ix_path` pour l'ordre intra-transaction et `source` pour la
     qualite (`event+instruction` > `event` > `instruction` > `log`).
8. Filtrage qualite recommande : ignorer les events `source="instruction"`
   sans montant pour les swaps/claims si l'objectif est un PnL exact ; garder
   les `position_create`/`bin_array_init` instruction-only.

## Notes

- L'IDL `vendor/dlmm-sdk/idls/dlmm.json` ne contient pas les `fields` des
  events : le decodeur les resout par le type du meme nom (`Swap`,
  `Swap2Evt`, ...). Si un IDL future contient `fields`, il est utilise
  directement.
- Les discriminators manquants sont derives par
  `sha256("global:<ix>")`, `sha256("event:<Event>")`,
  `sha256("account:<Account>")` (compatibilite Anchor).
- `DecodeError`/`UnknownDiscriminatorError` sont exportes pour les appelants ;
  `decode_transaction_detailed` les transforme en warnings par transaction.
