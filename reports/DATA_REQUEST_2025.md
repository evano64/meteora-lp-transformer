# DATA_REQUEST_2025 — devis pour un dataset Meteora DLMM exact, février 2025

Date : 2026-11-19
Objet : demande de devis pour un cut custom **février 2025** (28 jours) sur les pools Meteora DLMM sélectionnés, avec snapshots d'état au début de la fenêtre.

Ce document est une demande de devis, pas une commande. Les prix indiqués « indicatifs » viennent de pages publiques ou d'estimations ; aucun prix n'est garanti. Aucun secret, clé ou credential n'est inclus.

---

## 1. Périmètre exact

| Paramètre | Valeur |
|---|---|
| Réseau | Solana mainnet |
| Programme | `LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo` (Meteora DLMM) |
| Début | `2025-02-01 00:00:00 UTC` (slot `317 661 531`) |
| Fin | `2025-03-01 00:00:00 UTC` (slot `323 756 377`, exclusif) |
| Durée | 28 jours |
| Pools | 300 pools (liste complète) ; **150 recommandés** pour le premier dataset |
| Volume couvert | 19,8 Md$ (total DLMM février 2025, DefiLlama) ; 150 recommandés = 18,64 Md$ (94,0 %) ; 300 pools = 18,93 Md$ (95,5 %) |
| Swaps estimés | ~361 M pour 150 pools ; ~389 M pour 300 pools |
| Événements de liquidité estimés | ~5,7 M (add/remove/claim/position) pour 150 pools |

**Pièces à joindre au devis** :
- `runs_agent/feb2025_pools_top300.csv` (300 lignes, à joindre en pièce jointe).
- `runs_agent/feb2025_pool_manifest.json` (métadonnées et couverture).

**Références de la liste** :
- `runs_agent/feb2025_pool_manifest.json` : manifeste complet (150 recommandés + 300).
- `runs_agent/feb2025_pools_top300.csv` : table plate, colonnes `pool`, `name`, `bin_step`, `quote`, `created_utc`, `swaps_sampled`, `volume_usd_month_est`, `fee_bps_avg`, `recommended_150`.
- `runs_agent/sqd_feb2025/pools_ranked_feb2025.json` : classement complet des 1 998 pools échantillonnés.

**Méthode de sélection** (à titre indicatif) : 8 fenêtres de ~450 slots réparties sur février, événements `Swap`/`AddLiquidity`/`RemoveLiquidity`/`ClaimFee`/`PositionCreate` lus via SQD Portal, volumes USD ancrés sur le total DefiLlama DLMM de février 2025 (19 818 300 095 $) au prorata. Les volumes par pool sont des estimations, pas des mesures exactes.

### Top 20 des pools recommandés

| # | token | pool | bin_step | quote | volume févr. est. | fee bps | créé |
|---:|---|---|---:|---|---:|---:|---|
| 1 | LIBRA-SOL | `13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD` | 20 | SOL | 2 173 M$ | 118 | 2025-02-14 |
| 2 | Fartcoin-SOL | `6wJ7W3oHj7ex6MVFp2o26NSof3aey7U8Brs8E371WCXA` | 20 | SOL | 969 M$ | 56 | 2024-10-28 |
| 3 | GRIFFAIN-SOL | `B8t6HyaVQddYZnFihN27w9vSTfY9AdKpV6oCMbZMobjA` | 20 | SOL | 832 M$ | 21 | 2024-12-12 |
| 4 | TRUMP-USDC | `9d9mb8kooFfaD3SctgZtkxQypkshx6ezhbKio89ixyy2` | 50 | USDC | 814 M$ | 10 | 2025-01-18 |
| 5 | Fullsend-SOL | `Hk7ZKocHXCZ59XLxKSVH9Twm6jVvLZW7gyMq6onhh4gM` | 80 | SOL | 675 M$ | 182 | 2025-02-12 |
| 6 | Fartcoin-SOL | `BhjvwZoCir2jqVrdGemebDFmTeMW3eENFrxYffkPfj1Y` | 80 | SOL | 588 M$ | 110 | 2024-11-27 |
| 7 | jellyjelly-SOL | `94GevKgX3yofzQgRrNfdyVwJUBWLBbxgAxpT5SRfw7nB` | 20 | SOL | 524 M$ | 76 | 2025-01-30 |
| 8 | GFM-SOL | `8WRUYRJhkwfnguVs7VYUmSzFF7e9dyW8ovWPFttxgcth` | 100 | SOL | 520 M$ | 292 | 2025-01-23 |
| 9 | LIBRA-SOL | `3DMUfMxguNdSQYXWLQjYP4U7k6wa57QeLRBoLA6vTZ9S` | 100 | SOL | 495 M$ | 269 | 2025-02-14 |
| 10 | LIBRA-USDC | `BzzMNvfm7T6zSGFeLXzERmRxfKaNLdo4fSzvsisxcSzz` | 100 | USDC | 441 M$ | 152 | 2025-02-14 |
| 11 | pep-SOL | `46wU93tUZX7nYaLXxyKFZXZKRVVHHBHqAVWLGosyzhXy` | 100 | SOL | 437 M$ | 268 | 2025-02-06 |
| 12 | SOL-USDC | `5rCf1DM8LjKTw4YqhnoLcngyZYeNnQqztScTogYHAS6` | 4 | SOL | 427 M$ | 5 | 2024-03-30 |
| 13 | Fartcoin-SOL | `9ujk9iEXKdUmARAdQYv5qJsoZ8qiUL7u66eqVkHfWpuB` | 400 | SOL | 425 M$ | 145 | 2025-02-01 |
| 14 | Duo-SOL | `4mrBJAxi6sNBniqFxQq1ovUbQPsJLfFk9VDyTkPD9cCc` | 100 | SOL | 411 M$ | 243 | 2025-02-11 |
| 15 | SSE-SOL | `68NfGyJSewnqj5ySuk6tD3VkfgWdRC1VqmyXAKUgkERU` | 80 | SOL | 388 M$ | 118 | 2025-02-05 |
| 16 | LIBRA-SOL | `C9iRC9yEF9btUskde41pwKzTuQce3hRoRuWbUGJkVWav` | 80 | SOL | 371 M$ | 208 | 2025-02-14 |
| 17 | BROOD-SOL | `8PhR9z5pLnhaadrJ15BsoYn3sBq43cGXurJQ7mZGAGLc` | 100 | SOL | 367 M$ | 289 | 2025-01-31 |
| 18 | SOL-USDC | `8gJ7UWboMeQ6z6AQwFP3cAZwSYG8udVS2UesyCbH79r7` | 10 | SOL | 361 M$ | 2 | 2024-05-18 |
| 19 | LIBRA-SOL | `3mZgXnAe9S1MWa5gq6CcZe1pRcGSAGTzTMByNkFjX5sk` | 50 | SOL | 356 M$ | 196 | 2025-02-14 |
| 20 | jellyjelly-SOL | `Hr3byzHKDa7U9MgnfNr9tvRxzvX7fz3sZLgfDgPHGQ15` | 100 | SOL | 334 M$ | 209 | 2025-01-29 |

> La source de vérité est `runs_agent/feb2025_pools_top300.csv` et `runs_agent/feb2025_pool_manifest.json`, pas ce tableau. Les volumes sont des estimations (±2×), pas des mesures exactes.

---

## 2. Livrables demandés

### 2.1 Priorité 1 — événements décodés (obligatoire)

Livrer une ligne par événement, avec au minimum les tables suivantes :

| Table | Colonnes minimales |
|---|---|
| `swap_event` | `ts`, `slot`, `tx_index`, `ix_path`, `sig`, `lb_pair`, `from`, `start_bin_id`, `end_bin_id`, `amount_in`, `amount_out`, `swap_for_y`, `fee`, `protocol_fee`, `host_fee`, `fee_bps` |
| `swap2_evt_event` | idem + `amount_left`, `mm_fee`, `limit_order_fee`, `fees_on_input`, `fees_on_token_x` |
| `add_liquidity_event` | `ts`, `slot`, `tx_index`, `ix_path`, `sig`, `lb_pair`, `from`, `position`, `amounts`, `active_bin_id` |
| `remove_liquidity_event` | idem |
| `claim_fee_event` / `claim_fee2_event` | `ts`, `sig`, `lb_pair`, `position`, `owner`, `fee_x`, `fee_y` |
| `position_create_event` | `ts`, `sig`, `lb_pair`, `position`, `owner` |
| `position_close_event` | `ts`, `sig`, `position`, `owner` |
| `rebalancing_event` | `ts`, `sig`, `lb_pair`, `position`, `owner`, `active_bin_id`, `x_withdrawn_amount`, `x_added_amount`, `y_withdrawn_amount`, `y_added_amount`, `x_fee_amount`, `y_fee_amount`, `old_min_id`, `old_max_id`, `new_min_id`, `new_max_id` |
| `initialize_position` / `initialize_position2` | `ts`, `sig`, `payer`, `position`, `lb_pair`, `owner`, `lower_bin_id`, `width` |
| `initialize_bin_array` | `ts`, `sig`, `lb_pair`, `bin_array`, `index` |
| `initialize_lb_pair2` | `ts`, `sig`, `lb_pair`, `token_mint_x`, `token_mint_y`, `active_id`, `params` (bin_step, fee config) |
| `lb_pair_create_event` | `ts`, `sig`, `lb_pair`, `bin_step`, `token_x`, `token_y` |
| `place_limit_order` / `cancel_limit_order` | `ts`, `sig`, `lb_pair`, `limit_order`, `owner`, `params`, `bins` |
| `composition_fee_event` | `ts`, `sig`, `from`, `bin_id`, `token_x_fee_amount`, `token_y_fee_amount`, `protocol_token_x_fee_amount`, `protocol_token_y_fee_amount` |
| `claim_reward_event` / `claim_reward2_event` | `ts`, `sig`, `lb_pair`, `position`, `owner`, `reward_index`, `total_reward` |
| `withdraw_protocol_fee` | `ts`, `sig`, `lb_pair`, `max_amount_x`, `max_amount_y` |

**Champs de jointure obligatoires** : `sig` (signature base58), `slot`, `tx_index`, `ix_path` (liste d'entiers, chemin top-level + inner), `ts` (millisecondes UTC). Si le fournisseur ne peut pas garantir `ix_path`, fournir au minimum `sig` + `instruction_index` + `parent_index`.

### 2.1bis Mapping vers le schéma canonique du reconstructeur

Si le fournisseur peut livrer directement le schéma canonique, utiliser ce mapping (sinon, le pipeline le fera) :

| Champ fournisseur | Champ canonique | Remarque |
|---|---|---|
| `ts` | `timestamp` | millisecondes UTC |
| `sig` | `signature` | base58 |
| `lb_pair` | `pool` | adresse du pool |
| `swap_for_y` | `swap_for_y` | booléen |
| `start_bin_id` / `end_bin_id` | `start_bin` / `end_bin` | entiers signés |
| `amount_in` / `amount_out` | `amount_in` / `amount_out` | unités brutes |
| `fee` / `protocol_fee` / `host_fee` | `fee` / `protocol_fee` / `host_fee` | ne pas oublier `protocol_fee` |
| `amounts` (add/remove) | `amount_x` / `amount_y` | totaux |
| `bin_liquidity_removal` | `bin_remove_bps` | liste `[bin_id, bps]` |
| `lower_bin_id` + `width` | `lower_bin` / `upper_bin` | `upper = lower + width - 1` |
| `fee_x` / `fee_y` | `fee_x` / `fee_y` | claims |
| `type` | `type` | `swap`, `add_liquidity`, `remove_liquidity`, `claim_fee`, `position_create`, `position_close`, `rebalance`, `limit_order_place`, `limit_order_cancel` |

Le reconstructeur attend les événements triés par `(timestamp, slot, tx_index, ix_path, signature, type)`. Fournir `ix_path` correct est indispensable pour les swaps multiples et les CPI.

### 2.2 Priorité 2 — instructions brutes (recommandé)

Pour audit et ré-extraction, livrer aussi les instructions DLMM brutes :

| Colonne | Type | Sens |
|---|---|---|
| `block_timestamp` | timestamp UTC ms | horodatage |
| `slot` | uint64 | slot |
| `tx_signature` | string | signature |
| `tx_index` | uint32 | index de la transaction dans le bloc |
| `ix_index` | uint32 | index de l'instruction dans la transaction |
| `parent_index` | int32 nullable | index parent si inner instruction |
| `program_id` | string | `LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo` |
| `accounts` | list<string> | comptes de l'instruction, dans l'ordre |
| `data` | string | données brutes (base58 ou hex, préciser) |
| `is_inner` | bool | true si CPI |

**Pourquoi** : permet de vérifier le décodage, de recalculer les montants et de corriger un schéma sans racheter les données.

### 2.3 Priorité 1 — snapshots d'état au 2025-02-01 00:00 UTC (critique)

Sans ces snapshots, les pools créés avant février ne sont pas reconstructibles exactement. Demander :

| Compte | Colonnes | Portée |
|---|---|---|
| `LbPair` | `pubkey`, `token_x_mint`, `token_y_mint`, `bin_step`, `active_id`, `reserve_x`, `reserve_y`, `protocol_fee_pct`, `base_fee_pct`, `collect_fee_mode`, `pair_type`, `status` | 1 par pool |
| `BinArray` | `pubkey`, `lb_pair`, `index`, 70 × (`amount_x`, `amount_y`, `liquidity_supply`) | tous les bin arrays des pools |
| `PositionV2` | `pubkey`, `lb_pair`, `owner`, `lower_bin_id`, `upper_bin_id`, `liquidity_shares`, `fee_infos`, `reward_infos` | toutes les positions ouvertes au 2025-02-01 |
| `Mint` / token metadata | `mint`, `decimals`, `supply`, `symbol` | tous les mints des pools |

**Format** : Parquet, une ligne par compte, avec `snapshot_slot` et `snapshot_ts`. Si le fournisseur ne peut pas produire de snapshot historique, le dire explicitement et proposer un replay depuis la création du pool (avec le nombre d'événements et le prix).

### 2.4 Priorité 3 — métadonnées et prix

| Donnée | Colonnes |
|---|---|
| Pools | `pool`, `name`, `bin_step`, `token_x_mint`, `token_y_mint`, `decimals_x`, `decimals_y`, `created_at`, `fee_config` |
| Prix journaliers | `date`, `mint`, `price_usd`, `source`, `confidence` (au moins SOL, USDC, USDT, et les quote tokens des pools) |
| Tokens | `mint`, `symbol`, `name`, `decimals`, `is_token_2022` |

Si les prix memecoins ne sont pas disponibles, le dire ; le dataset utilisera le côté SOL/USDC et laissera `price_usd = null` pour les autres.

---

## 3. Format Parquet

| Exigence | Spécification |
|---|---|
| Format | Apache Parquet, colonnes natives, pas de JSON dans une colonne sauf pour les champs imbriqués (`params`, `amounts`, `bins`) |
| Compression | ZSTD |
| Partitionnement | `table/date=YYYY-MM-DD/part-0000.parquet` (ou `table/pool=.../date=...`) |
| Types | timestamps UTC ms (`timestamp[ms, tz=UTC]`) ; montants en `uint64` ou `decimal256(76,0)` pour les u128 ; jamais de float pour les montants |
| Encodage des montants | unités brutes on-chain, avec `decimals_x`/`decimals_y` séparés |
| Nullabilité | explicite ; ne pas remplacer `null` par 0 |
| Manifest | `manifest.json` par run : tables, colonnes, types, nombre de lignes, min/max ts, slots, SHA256 de chaque fichier, version de schéma |
| Checksums | SHA256 par fichier |
| Licence | préciser la licence de redistribution et les conditions d'attribution |
| Livraison | GCS/S3 + lien de téléchargement, ou disque dur si > 500 Go |

---

## 4. Contrôles qualité exigés

### 4.1 Complétude

- 28 jours présents, 288 bougies de 5 min par jour et par pool (ou expliquer les trous).
- Chaque pool du manifeste a au moins 1 swap sur la fenêtre ; sinon le signaler.
- Aucun `ts` nul ; aucun `slot` nul ; aucun `sig` vide.
- Couverture par jour : nombre de swaps, adds, removes, claims, positions ; comparaison à un échantillon indépendant (SQD) sur 1 jour.

### 4.2 Exactitude

- Vérifier l'ordre des comptes sur un échantillon : pour `swap`/`swap2`, `accounts[0]` doit être le `lb_pair` ; pour `add_liquidity`/`remove_liquidity`, `accounts[0]` est la position et `accounts[1]` le `lb_pair`. Si l'ordre diffère, le documenter et fournir un mapping par type d'instruction.
- `swap_event.fee = mm_fee + protocol_fee + host_fee + limit_order_fee` pour `Swap2Evt` ; `Swap.fee` pour `Swap`.
- `amount_in`/`amount_out` en unités brutes ; vérifier 20 swaps au hasard contre Solscan/RPC.
- `end_bin_id` du swap = bin active après le swap ; vérifier la cohérence avec le reconstructeur.
- `position_create` + `initialize_position` : `upper_bin = lower_bin + width - 1`.
- `initialize_bin_array` : `index` couvre `[70*index, 70*index+69]`.
- `add_liquidity` : `bin_liquidity_dist` en montants absolus, pas en poids (ou fournir la conversion).
- `remove_liquidity` : `bps_to_remove` par bin, pas des shares.
- `claim_fee` : `fee_x`/`fee_y` en unités brutes, pas en USD.

### 4.3 Invariants de reconstruction

- `reserve_x >= 0`, `reserve_y >= 0`.
- `tracked + unattributed == supply` pour chaque bin.
- Somme des `volume_in_bin` = `volume` du pool ; somme des `fees_in_bin` = `fees`.
- Aucun bin avec `amount_x < 0`, `amount_y < 0`, `supply < 0`.
- `active_bin` dans `[-443636, 443636]` et prix Q64.64 représentable.
- Taux de `swap_out_mismatch` < 1 %, `swap_end_bin_mismatch` < 0,5 %, `claim_exceeds_tracked_fees` < 0,1 %.

### 4.4 Déduplication

- Clé primaire proposal : `(sig, ix_path, event_type)`.
- Si le fournisseur livre en at-least-once, dédupliquer sur toutes les colonnes métier (hors `ingest_ts` et flag interne) ; ne pas se contenter de `(sig, ix_path)`.
- Documenter le taux de doublons par table et par jour.

### 4.5 Qualité des métadonnées

- `decimals` on-chain vs API : 0 mismatch toléré ; lister les tokens non résolus.
- `symbol` manquant : acceptable, mais lister.
- `created_at` du pool : cohérent avec `initialize_lb_pair2` / `LbPairCreate`.
- `bin_step` cohérent avec `LbPair`.

---

## 5. Questions à poser au fournisseur

### Couverture

1. Confirmez-vous la disponibilité de **février 2025** en cut custom ? Le tarif standard « last 12 months » ne le couvre pas (il s'arrête ~nov. 2025).
2. Le cut peut-il être limité aux **300 pools** du manifeste, ou est-il facturé sur tout le programme ?
3. Fournissez-vous les **inner instructions / CPI** ? Les swaps DLMM sont souvent des CPI de routeurs ; sans inner, la couverture est incomplète.
4. Fournissez-vous les **snapshots LbPair/BinArray/PositionV2 au 2025-02-01** ? Si non, pouvez-vous fournir un replay depuis la création de chaque pool, et à quel prix ?
5. Quelle est la couverture exacte (slots, jours, trous connus) et le taux de `not_found` ?

### Prix et délai

6. Prix pour : (a) 150 pools, 20 tables essentielles ; (b) 300 pools, 79 tables ; (c) avec snapshots ; (d) sans snapshots.
7. Prix pour un **échantillon 1 pool / 1 jour** (LIBRA-SOL, 2025-02-15) livré avant le cut complet.
8. Délai de livraison pour l'échantillon et pour le cut complet.
9. Conditions de paiement (USDC/SOL, facture, TVA) et devise.
10. Que se passe-t-il en cas de données manquantes ou de qualité insuffisante ? Remplacement, remboursement, crédit ?

### Schéma et qualité

11. Fournissez-vous un schéma documenté, un manifest et des SHA256 par fichier ?
12. Quel est le taux de doublons attendu (at-least-once) et comment sont-ils identifiés ?
13. Les montants sont-ils en unités brutes ? Les `decimals` sont-ils fournis ?
14. Les timestamps sont-ils en UTC ms ? Les slots sont-ils finalisés ?
15. Pouvez-vous fournir un échantillon de 1 000 lignes par table pour validation avant achat ?

### Licence

16. La licence autorise-t-elle l'usage commercial, l'entraînement de modèles et la redistribution interne ?
17. Faut-il une attribution ? Un logo ? Une mention dans les publications ?

---

## 6. Alternatives et ordre de préférence

| Option | Quand l'utiliser | Coût indicatif | Remarque |
|---|---|---|---|
| **BigQuery public** | Credentials GCP disponibles ; dry run < 45 To ; crédit actif et facturation vérifiée | 44–212 $ (est.) | Voie principale ; un seul scan ; export Parquet ; pas d'état initial |
| **SQD Portal** | Pas de GCP ; besoin d'un pilote rapide ; budget 198–499 $ | 0 $ (public, pilote) / 198 $ / 499 $ | 80–100 Go à streamer ; plan public limité ; pas d'état initial |
| **datastore.sh custom cut** | Devis < ~300 $ et snapshots inclus | devis ; full history 2 000 $ | Moins de dev ; tables typées ; doublons 7–10 % |
| **Corvus Labs** | Besoin de snapshots au 2025-02-01 | devis | Seule piste crédible pour l'état historique back to genesis |
| **Archive RPC + replay** | Dernier recours | crédits + semaines | 361 M `getTransaction` ; trop lent pour un mois complet |

**Ordre recommandé** :
1. Pilote LIBRA-SOL avec SQD public (gratuit, 1 pool / 1 jour).
2. Dry run BigQuery février (gratuit) pour trancher le coût.
3. Devis datastore.sh custom + snapshots ; devis Corvus pour les snapshots.
4. Achat du cut complet seulement si le prix et les snapshots sont acceptables.
5. Sinon, SQD Starter+extension ou Growth.

---

## 7. Annexes

### 7.1 Requête BigQuery de référence (à adapter)

```sql
-- Dry run d'abord :
-- bq query --dry_run --use_legacy_sql=false < cette requete

EXPORT DATA
OPTIONS (
  uri = 'gs://<bucket>/meteora_dlmm/2025-02/part-*.parquet',
  format = 'PARQUET',
  compression = 'ZSTD',
  overwrite = true
)
AS
SELECT
  block_timestamp,
  block_slot,
  tx_signature,
  `index`        AS ix_index,
  parent_index,
  program_id,
  accounts,
  data
FROM `bigquery-public-data.crypto_solana_mainnet_us.Instructions`
WHERE block_timestamp >= TIMESTAMP('2025-02-01 00:00:00+00')
  AND block_timestamp <  TIMESTAMP('2025-03-01 00:00:00+00')
  AND program_id = 'LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo';
```

**Ne pas** ajouter `LIMIT` en espérant réduire le coût : BigQuery facture les octets référencés, pas les lignes retournées. Un `SELECT * LIMIT 1M` sur cette table a déjà coûté ~10 000 $ à une équipe.

### 7.2 Requête SQD de référence

```json
{
  "type": "solana",
  "fromBlock": 317661531,
  "toBlock": 323756377,
  "fields": {
    "block": {"number": true, "timestamp": true},
    "instruction": {"accounts": true, "data": true, "transactionIndex": true}
  },
  "instructions": [{
    "programId": ["LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"],
    "d8": ["0xe445a52e51cb9a1d"]
  }]
}
```

`d8 = e445a52e51cb9a1d` filtre les CPI d'events Anchor ; le second discriminator (8 octets suivants) donne le type d'event (`Swap`, `AddLiquidity`, etc.). Pour les instructions, filtrer sur `swap` (`f8c69e91e17587c8`), `swap2` (`414b3f4ceb5b5b88`), etc.

### 7.3 Fichiers de référence dans le workspace

| Fichier | Contenu |
|---|---|
| `runs_agent/feb2025_pool_manifest.json` | 150 recommandés + 300 pools, métriques, couverture |
| `runs_agent/feb2025_pools_top300.csv` | table plate pour le fournisseur |
| `runs_agent/sqd_feb2025/sample_pools.json` | agrégats bruts de l'échantillon SQD |
| `runs_agent/sqd_feb2025/pool_metadata.json` | métadonnées API Meteora + fallback RPC |
| `runs_agent/sqd_feb2025/pools_ranked_feb2025.json` | classement complet |
| `runs_agent/sqd_feb2025/sample_events.py` | script d'échantillonnage reproductible |
| `runs_agent/sqd_feb2025/analyze_sample.py` | calcul des volumes/frais |
| `runs_agent/build_manifest.py` | construction du manifeste |

### 7.4 Ce qu'il ne faut pas demander

- Pas de prix « garanti » : les prix ci-dessus sont des estimations.
- Pas de promesse de rendement ou de performance de stratégie.
- Pas de données personnelles, clés privées ou credentials.
- Pas de `SELECT *` sur la table BigQuery complète.
- Pas d'achat datastore.sh full history 2 000 $ sans vérifier les snapshots d'état.
