# REAL_DATA_GAP — dataset exact sur un mois 2025

Date : 2026-11-19
Workspace : `/tmp/opencode/lp_agents/data_gap`
Périmètre : dataset Meteora DLMM exact (swaps, bin IDs, add/remove/claims, état des bins, agrégats 5 min) sur **un mois complet de 2025**.

> **Pivot assumé.** Le projet initial visait 2026. La date n'est pas importante pour l'entraînement : ce qui compte est la représentativité des régimes, la complétude et le coût. Ce document abandonne 2026 et choisit un mois 2025 couvert par une source gratuite ou peu chère.

---

## 1. Résumé exécutif

**Mois recommandé : février 2025** (`2025-02-01 00:00:00Z` → `2025-03-01 00:00:00Z`, 28 jours, slots `317 661 531` → `323 756 377`).

Pourquoi février et pas mars :

| Critère | Janvier 2025 | **Février 2025** | Mars 2025 |
|---|---|---|---|
| Couverture BigQuery public | complète (31 j) | **complète (28 j)** | 31 j moins les 6 dernières heures (fin 2025-03-31 17:42 UTC) |
| Volume DLMM Meteora (DefiLlama) | 38,4 Md$ **sur 17-31 janv. seulement** (série DLMM absente avant le 17) | **19,8 Md$ sur tout le mois** | 12,0 Md$ |
| Activité / régimes | pré-mania + mania TRUMP/MELANIA + post-mania | normal + choc LIBRA (14 févr.) + reprise/déclin | déclin post-mania, volume faible |
| Coût scan BigQuery (est.) | le plus élevé | **le plus faible des mois complets** | moyen |
| Qualité de fenêtre | complète | **complète** | tronquée |
| Liste de pools | 2 439 pools échantillonnés | **1 998 pools échantillonnés** | non échantillonné |

**Verdict** : février 2025 est le meilleur compromis complétude / coût / représentativité. Janvier reste un excellent second mois (stress-test mania) si le budget permet deux mois, et il est devant si l'objectif unique est le volume/les frais maximaux. Mars n'est pas recommandé : dernière journée tronquée et régime le moins intéressant.

**Ce qui manque encore** pour un dataset réellement exact :
1. Les instructions/événements DLMM bruts de février 2025 (BigQuery ou SQD Portal — les deux fonctionnent, voir §5).
2. **L'état des comptes au 1er février 2025** (LbPair, BinArray, PositionV2) pour les pools créés avant cette date. C'est le trou le plus dur : les RPC standards ne savent pas lire un compte à un slot passé, et les API « historical accounts » de Helius/Alchemy ne remontent pas avant juillet/septembre 2025.
3. Les métadonnées tokens (décimals, symboles) des tokens morts, et les prix USD historiques.
4. Les cas non modélisés : limit orders, rewards, Token-2022, transfer fees, reorgs.

**Recommandation d'acquisition** : BigQuery public, un seul scan de février, avec **dry run obligatoire** avant exécution. Coût estimé 44–212 $ selon la taille de la partition (centre ~120 $), couvert par le crédit GCP de 300 $. Fallback : SQD Portal (Starter + extension 250 Go ≈ 198 $, ou Growth 499 $) si le dry run dépasse ~45 To ou si les credentials GCP manquent.

---

## 2. Ce qui est vérifié, ce qui est estimé

### 2.1 Vérifié dans cette mission

| Fait | Preuve |
|---|---|
| SolArchive ne couvre **pas** février 2025 | Le README revendique « October 2020 – Present », mais le listing réel des fichiers `txs/` ne contient que 477 jours : 2020-10 → 2021-12 et 2025-11-01 → 2025-12-05. Aucun jour entre 2022-01 et 2025-10. |
| SolArchive total = 8,72 To | Fiche Hugging Face du dataset. |
| BigQuery public s'arrête au **2025-03-31 17:42:02 UTC** | Forum Google Developer + article de référence ; non requêté ici faute de credentials. |
| L'API Meteora ne permet pas de classer février 2025 | `volume/history` et `ohlcv` renvoient 0 ou des valeurs sporadiques avant septembre 2025 (testé sur TRUMP-USDC, MELANIA-USDC, LIBRA-SOL, Fartcoin-SOL, SOL-USDC). Les métriques `cumulative_metrics` sont, elles, disponibles. |
| SQD Portal permet de lire février 2025 | 8 fenêtres de ~450 slots échantillonnées : 1 998 pools, 274 242 swaps décodés, 3 577 slots. |
| datastore.sh ne vend pas février 2025 au tarif standard | Page dataset : latest month 200 $, last 6 months 500 $, last 12 months 1 000 $, full history 2 000 $. Février 2025 est à ~21 mois de nov. 2026 → seule l'offre full history (2 000 $) le couvre, hors budget ; un cut custom est possible sur devis. |
| datastore.sh ne fournit pas d'état de comptes | Les 79 tables sont 55 instructions + 24 events. Aucune table LbPair/BinArray/Position. |
| Les API historical accounts sont trop récentes | Helius : à partir du slot 444 959 999 (7 sept. 2026). Alchemy : à partir de juillet 2025. Corvus Labs revendique l'historique depuis genesis (à vérifier et chiffrer). |

### 2.2 Estimé (à confirmer)

| Estimation | Valeur | Méthode |
|---|---|---|
| Taille de la table `Instructions` BigQuery | ~510 To | Rapport public d'une facture BigQuery (509,89 To scannés pour un `SELECT * LIMIT 1M`). Ordre de grandeur à vérifier par dry run. |
| Taille de la partition février 2025 | 8–35 To (centre ~20 To) | 510 To / ~54 mois, corrigé de la croissance d'activité 2024-2025. Le dry run tranchera. |
| Coût du scan février | 44–212 $ (centre ~120 $) | 6,25 $/To, 1 To gratuit/mois, 8–35 To. |
| Swaps DLMM février 2025 | ~467 M | 274 242 swaps échantillonnés × 1 704 (6 094 847 slots / 3 577 slots). Incertitude ~2×. |
| Volume des 150 pools recommandés | 18,64 Md$ (94,0 % du total) | Allocation du total DefiLlama 19,818 Md$ au prorata des volumes échantillonnés. |
| Taille Parquet du dataset (150 pools) | ~39 Go | Voir §6. |
| Taille Parquet du dataset (300 pools) | ~63 Go | Voir §6. |

---

## 3. Pourquoi 2026 est abandonné

Les 115 fenêtres du manifest `runs/selected_dataset` sont majoritairement en 2026 (110/115 commencent en 2026). Or :

- BigQuery public s'arrête au 31 mars 2025.
- SolArchive n'a ni 2026-01→10, ni 2025-01→10 ; il n'a que nov.–déc. 2025 en plus de 2020-2021.
- L'API Meteora ne remonte pas assez loin pour reconstruire les bins.
- datastore.sh ne couvre 2026 que via « latest month » (200 $) ou full history (2 000 $), et ne fournit pas l'état initial.

Un dataset 2026 exact coûterait donc soit 2 000 $ (datastore full history), soit des semaines de RPC archive. Un mois 2025 est strictement meilleur pour un premier dataset exact.

---

## 4. État des sources pour février 2025

| Source | Ce qu'elle donne | Ce qui manque | Coût | Verdict |
|---|---|---|---|---|
| **BigQuery public** `crypto_solana_mainnet_us` | Instructions brutes (top-level + inner), Transactions, Accounts, Token Transfers, jusqu'au 2025-03-31 17:42 UTC | Pas de tables décodées DLMM ; `data` en base58 à décoder ; pas d'état de comptes fiable/abordable ; scan de la partition mensuelle | 44–212 $ (est.) | **Voie principale** |
| **SQD Portal** `solana-mainnet` | Instructions et events DLMM filtrables par programme, discriminator, `mentionsAccount` ; history back to genesis | Même limite : pas d'état de comptes ; data volume compté (25 Go Starter, 400 Go Growth) | 0 $ (public, ~50 Mo/mois) / 99 $ / 499 $ | **Voie pilote + fallback** |
| **SolArchive** | Transactions 2020-2021 + nov.–déc. 2025 | **Rien en février 2025** ; pas d'instructions décodées | gratuit | Inutilisable ici |
| **datastore.sh Meteora DLMM** | 79 tables décodées (instructions + events), Parquet, manifest, checksums | Pas d'état de comptes ; full history 2 000 $ ; doublons at-least-once 7–10 % ; cut custom sur devis | 2 000 $ ou devis | **Fallback si devis < ~300 $** |
| **Corvus Labs** | `getAccountInfo`/`getMultipleAccounts` à un slot passé, back to genesis (revendiqué) | Prix inconnu ; couverture à valider ; pas de bulk | devis | **Seule piste crédible pour l'état initial** |
| **Helius / Alchemy archive** | Comptes historiques | Couverture seulement sept. 2026 / juil. 2025 → **inutilisable pour février 2025** | — | Non |
| **Triton Superbank / Old Faithful** | Transactions et signatures depuis genesis | Pas d'état de comptes ; replay lourd | devis / self-host | Replay de secours |
| **RPC public `getSignaturesForAddress`** | Signatures récentes | Ne remonte pas à février 2025 | gratuit | Non |

---

## 5. Ce qui manque exactement, par source

### 5.1 BigQuery public

**Présent** : `Instructions` avec `block_timestamp`, `block_slot`, `tx_signature`, `index`, `parent_index`, `accounts` (liste des comptes de l'instruction), `data` (base58), `program_id`. Les inner instructions (CPI) sont incluses d'après le schéma (`parent_index`) ; **à vérifier sur un échantillon** : si les swaps DLMM routés par Jupiter ne sont pas dans la table, la couverture serait incomplète et il faudrait passer par SQD/datastore.sh.

**Manquant** :
- Aucune table DLMM décodée : il faut filtrer `program_id = LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo`, exporter, puis décoder avec `meteora_lp/indexer/decode.py`.
- Le champ `accounts` ne donne pas le **rôle** des comptes : pour `add_liquidity`, `accounts[0]` est la position et `accounts[1]` le pool ; pour `swap`, `accounts[0]` est le pool. Le décodeur doit mapper par type d'instruction.
- Pas de `token_x_mint`/`token_y_mint`/`decimals` dans les instructions ; il faut les obtenir via l'API Meteora (pools encore indexés) ou via `getAccountInfo` LbPair (état actuel, mints inchangés).
- Pas d'état de comptes au 1er février 2025. La table `Accounts` contient des snapshots avec `block_timestamp` et `program_data`, mais :
  - rien n'indique un clustering par `pubkey` (le Terraform ne déclare ni partitionnement ni clustering) ;
  - une requête ciblée sur ~75 000 comptes BinArray peut scanner des dizaines de To ;
  - le coût et la sémantique exacte (`retrieval_timestamp` vs `block_timestamp`) doivent être validés par un dry run.
- La table est énorme (~510 To) et **non partitionnée par jour** dans la définition Terraform ; les retours publics indiquent un partitionnement par `block_timestamp` au niveau mensuel. Un dry run est obligatoire.

**Ce qu'il faut demander/exécuter** :
```sql
-- 1) Dry run gratuit : mesurer les octets de la partition février 2025.
-- 2) Export des seules instructions DLMM vers GCS Parquet.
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

### 5.2 SQD Portal

**Présent** : instructions et events DLMM, y compris inner CPI, filtrables par `programId`, `d8`, `mentionsAccount` ; timestamps de bloc ; `isCommitted`/`error`.

**Manquant** :
- Pas d'état de comptes (LbPair/BinArray/Position).
- Le plan public est limité (~50 Mo/mois, 20 req/10 s) ; le mois complet fait ~80–100 Go non compressés.
- Les gros backfills sont limités à ~5 Mo/s (Starter) ou 20 Mo/s (Growth).
- Il faut boucler sur les réponses (le serveur renvoie un batch, pas toute la plage) et gérer les 429/529.

**Ce qu'il faut demander** : plan Starter + extension 250 Go (198 $) ou Growth (499 $), clé API, confirmation que le filtre `programId` + `d8` inclut bien les inner instructions, et débit garanti.

Note : la limite publique annoncée est ~50 Mo/mois ; cette session a téléchargé ~250 Mo sans blocage, mais il ne faut pas compter dessus pour un mois complet. Le plan public sert au pilote et à l'échantillonnage, pas au backfill de 28 jours.

### 5.3 datastore.sh

**Présent** : 79 tables typées, partitionnées par date, avec manifest et SHA256. Les tables `swap-event`, `swap2-evt-event`, `add-liquidity-event`, `remove-liquidity-event`, `claim-fee-event`, `position-create-event`, `rebalancing-event`, `initialize-position`, `initialize-bin-array`, `place-limit-order` couvrent l'essentiel.

**Manquant** :
- Aucune table d'état de comptes (LbPair/BinArray/PositionV2).
- Février 2025 n'est couvert que par **full history à 2 000 $** (ou un cut custom sur devis).
- Livraison at-least-once : 7–10 % de doublons de replay sur les tables à fort volume ; il faut dédupliquer sur toutes les colonnes métier, pas seulement `(sig, ix_path)`.
- Les montants de `swap-event` sont en unités brutes ; pas de décimals ni de prix USD.
- `remove-liquidity` donne des `bps_to_remove`, pas des shares ; le reconstructeur doit convertir.
- `add-liquidity-by-weight` donne des poids, pas des montants absolus.

**Ce qu'il faut demander** : cut custom février 2025, 250 pools, 20 tables essentielles, prix, délai, possibilité d'inclure un snapshot d'état au 2025-02-01.

### 5.4 Métadonnées tokens et prix

**Présent** : l'API Meteora `/pools/{address}` donne `name`, `bin_step`, `created_at`, `token_x/y` (mint, symbole, décimals), `pool_config`, `cumulative_metrics` — même pour des pools morts (testé sur LIBRA-SOL et TRUMP-USDC). DefiLlama `coins.llama.fi` donne le prix SOL historique (ex. 187,67 $ le 15 janv. 2025, 199,86 $ le 15 févr. 2025).

**Manquant** :
- Les tokens créés sur pump.fun et jamais listés n'ont pas de symbole via Jupiter/Meteora ; 198 pools sur 1 998 n'étaient pas dans l'API Meteora (décodés on-chain via LbPair).
- Les prix historiques des memecoins ne sont pas disponibles gratuitement pour février 2025 ; on ne peut valoriser que le côté SOL/USDC/USDT. Les pools quotés en un autre token n'ont pas d'estimation USD.
- Les décimals on-chain doivent être audités (certains tokens pump.fun ont 6 décimals, d'autres 9).

### 5.5 État initial des bins

C'est le point le plus critique. Pour reconstruire l'état au 1er février 2025, il faut :
- un snapshot LbPair (active_id, bin_step, reserves, fee config) ;
- un snapshot de chaque BinArray (70 bins, amount_x, amount_y, liquidity_supply) ;
- un snapshot des PositionV2 (owner, range, shares) pour attribuer les parts.

Aucune source gratuite ne le donne :
- Les RPC standards ne lisent que l'état courant.
- Helius historical accounts commence en septembre 2026 ; Alchemy en juillet 2025.
- BigQuery `Accounts` peut contenir des snapshots, mais le coût d'une requête ciblée sur 75 000 comptes est inconnu et probablement élevé.
- **Corvus Labs** revendique l'historique depuis genesis ; c'est la piste à chiffrer.
- Sinon : **replay depuis la création du pool**. Pour les pools créés en février (LIBRA, Fullsend, pep, Duo, SSE…), c'est court et exact. Pour les pools créés en 2024 (Fartcoin, TRUMP), cela ajoute des mois d'événements.

**Conséquence pratique** : le dataset exact "150 pools × février" n'est pas reconstructible sans snapshots pour les pools anciens. Trois options :
1. Acheter les snapshots (Corvus/datastore custom) — idéal.
2. Replay depuis la création pour chaque pool — exact mais 3–15× plus d'événements.
3. Restreindre le dataset aux pools créés en février 2025 — exact et court, mais seulement ~50–80 pools à fort volume, pas 150.

La recommandation est de demander les snapshots dans le devis et, en attendant, de faire le pilote sur un pool créé en février (LIBRA) pour valider la chaîne sans snapshot.

---

## 6. Volume, stockage, coût, temps

### 6.1 Nombre d'événements

Échantillon février 2025 : 8 fenêtres, 3 577 slots (0,059 % du mois), 274 242 swaps, 1 998 pools.

Extrapolation linéaire (×1 704) :

| Périmètre | Swaps/mois | Adds | Removes | Claims | Positions créées |
|---|---:|---:|---:|---:|---:|
| 150 pools recommandés | 361 M | 1,9 M | 1,6 M | 2,2 M | 1,7 M |
| 300 pools | 389 M | 2,1 M | 1,7 M | 2,3 M | 1,8 M |
| Tous les pools échantillonnés | 464 M | — | — | — | — |

Incertitude : ~2× sur les swaps (l'échantillon est concentré sur 8 fenêtres, pas sur 28 jours pleins).

### 6.2 Taille Parquet

Hypothèses : 465 bins non vides par pool (médiane du dataset 2026), 8 064 bougies de 5 min sur 28 jours, compression zstd, 30 octets/ligne `bin_state_5m`, 60 octets/ligne swap.

| Table | 150 pools | 300 pools |
|---|---:|---:|
| `swaps` (1 ligne/swap) | ~21,5 Go | ~23,1 Go |
| `bin_state_5m` | ~16,9 Go (562 M lignes) | ~33,7 Go (1 125 M lignes) |
| `pool_state_5m` | ~0,05 Go | ~0,1 Go |
| `liquidity_events` | ~0,3 Go | ~0,35 Go |
| `positions` | ~0,1 Go | ~0,2 Go |
| **Total Parquet** | **~39 Go** | **~57–63 Go** |
| + export brut DLMM BigQuery (temporaire) | ~20–40 Go | ~20–40 Go |

Le stockage n'est pas le problème. Le problème est la **RAM** : ne jamais charger `bin_state_5m` entier ; lire par pool/jour.

### 6.3 Coût BigQuery

| Scénario | Partition février | Coût (6,25 $/To, 1 To gratuit) |
|---|---:|---:|
| Bas | 8 To | ~44 $ |
| Central | 20 To | ~119 $ |
| Haut | 35 To | ~212 $ |
| Limite crédit 300 $ | ~48 To | ~294 $ |

Le dry run est gratuit et donne le chiffre exact. **Ne pas lancer la requête sans dry run** : la table fait ~510 To, et un `SELECT * LIMIT 1M` a déjà coûté ~10 000 $ à une équipe.

Frais annexes : stockage GCS de l'export (~20–40 Go) ≈ 0,5–1 $/mois ; egress GCS vers l'extérieur ≈ 2–5 $ pour 20–40 Go. Négligeable devant le scan. L'export BigQuery lui-même n'ajoute pas de coût de calcul au-delà du scan.

### 6.4 Temps d'extraction/décodage

| Étape | Temps estimé |
|---|---|
| Dry run BigQuery | < 1 min |
| Export BigQuery → GCS (20 To scannés) | 10–60 min |
| Téléchargement GCS → local (~20–40 Go) | 10–40 min |
| Décodage 361 M swaps + 6 M events (16 cœurs) | 1–4 h |
| Reconstruction 150 pools × 28 j (16 cœurs) | 2–8 h |
| Agrégation 5 min + écriture Parquet | 1–3 h |
| **Total** | **~1 jour machine** |

Le décodeur est en Python pur ; le débit réel dépend du CPU. Prévoir un test de débit sur 1 M d'événements avant de dimensionner.

---

## 7. Trous irréductibles

Même avec un mois 2025 complet et un budget illimité, certains éléments restent absents ou approximatifs.

| Trou | Impact | Réductible ? |
|---|---|---|
| **Limit orders** | Le moteur DLMM standard ne les gère pas. Ils existent depuis 2024 ; leur fréquence en février 2025 doit être mesurée sur les events `place-limit-order`. Le reconstructeur les ignore par défaut (`limit_order_ignored`) ou les traite comme de la liquidité normale (approximation). | Partiellement : données disponibles dans datastore.sh (`place-limit-order`), mais le moteur ne les modélise pas. |
| **État initial des bins** | Sans snapshot au 2025-02-01, les pools anciens ne sont pas exacts. Le replay depuis la création est exact mais coûteux. | Oui, avec Corvus/datastore snapshot ou replay. |
| **Positions initiales** | Le snapshot BinArray ne dit pas qui possède quoi ; les parts non attribuées restent dans `unattributed`. Les claims des positions anciennes sont payés depuis l'offset initial. | Oui, avec snapshot PositionV2. |
| **Frais par bin** | Le total par swap est exact ; la répartition par bin est proportionnelle, pas le taux dynamique exact de chaque bin. | Non, sauf si le fournisseur donne les frais par bin (aucun ne le fait). Approximation documentée. |
| **Rewards** | `claim_reward` est décodé mais non modélisé dans les réserves X/Y (tokens séparés). | Oui si on ajoute un ledger rewards ; hors périmètre. |
| **Token-2022 / transfer fees / rebasing** | Les montants sont ceux des events, sans frais de transfert ni rebase. | Non sans données Token-2022 dédiées. |
| **Reorgs / finalité** | Pas de gestion de rollback ; déduplication exacte seulement. | Oui en ne gardant que les slots finalisés (`finalized`), au prix d'un délai. |
| **Swaps exact-out** | Non reconstructibles en exact-in ; à exclure ou marquer non supportés. | Partiellement : l'event donne les montants, le reconstructeur peut les traiter comme des swaps exogènes. |
| **Add par weight** | `bin_liquidity_dist` contient des poids, pas des montants ; il faut convertir ou fallback `shape`. | Oui avec conversion au prix de la bin. |
| **Prix USD des memecoins** | Seuls SOL/USDC/USDT sont valorisables ; les pools quotés en token exotique n'ont pas d'USD. | Partiellement : prix historiques payants ou inférence par pool. |
| **Données manquantes / retards** | BigQuery s'arrête au 31 mars 2025 ; SQD peut avoir des trous ; datastore.sh a des doublons. | Oui par contrôles croisés et manifests. |

---

## 8. Options d'acquisition comparées

| Option | Ce qu'on obtient | Coût | Délai | Risques | Qualité |
|---|---|---|---|---|---|
| **A. BigQuery public, février 2025** | Instructions DLMM brutes complètes (top-level + inner), export Parquet, décodage maison | 44–212 $ (est.), couvert par 300 $ GCP | 1–2 jours | Scan de 20–35 To ; table non partitionnée par jour ; credentials à créer ; pas d'état initial | Exacte pour les events ; état initial à traiter |
| **B. SQD Portal, février 2025** | Instructions/events DLMM filtrables, back to genesis, sans credentials GCP | 0 $ (public, pilote) / 198 $ (Starter+250 Go) / 499 $ (Growth) | 1–3 jours | Plan public limité ; 80–100 Go à streamer ; pas d'état initial | Exacte pour les events ; même limite d'état |
| **C. datastore.sh custom cut** | 79 tables décodées, typées, partitionnées, manifest+SHA256 | Devis ; full history 2 000 $ | 3–10 jours | Prix inconnu ; pas d'état initial ; doublons 7–10 % | Très bonne, moins de dev |
| **D. Archive RPC + auto-indexation** | Transactions brutes, décodage maison | Crédits RPC + temps ; 361 M `getTransaction` | Semaines | Rate limits, coût, `not_found` sur vieux slots | Exacte mais très coûteuse en temps |
| **E. Collecte forward** | Données à partir de maintenant | ~0 $ | 28 jours d'attente | Pas de février 2025 ; biais de régime | Exacte mais hors sujet |

**Recommandation** : A en principal, B en fallback/pilote, C seulement si le devis custom est < ~300 $ et inclut les snapshots. D et E sont écartés.

**Pourquoi D (RPC archive) est écarté** : 361 M swaps → au plus ~361 M appels `getTransaction` (souvent moins, une transaction pouvant contenir plusieurs swaps), plus les adds/removes/claims. À 1 crédit/appel et ~5 $/M de crédits, cela fait ~1 800 $ ; à 2–5 crédits/appel, 3 600–9 000 $, hors retries (+10–15 %). En temps : 361 M / 200 req/s = 502 h ≈ 21 jours ; à 50 req/s = 84 jours. Sans compter les `not_found` sur les vieux slots et le développement du parser. C'est strictement plus cher et plus lent que BigQuery ou SQD.

---

## 9. Pilote 1 pool / 1 jour

**Pool** : LIBRA-SOL `13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD`
- créé le 2025-02-14 22:17 UTC, `bin_step=20`, top volume février (~2,17 Md$ estimés) ;
- choisi parce qu'il est **créé dans le mois** : pas besoin de snapshot historique, on replay depuis la création (état vide).

**Jour** : 2025-02-15 00:00 → 2025-02-16 00:00 UTC (premier jour complet après création).
**Fenêtre de replay** : 2025-02-14 22:17 → 2025-02-16 00:00 UTC (création → fin du jour).

**Chaîne** :
1. Récupérer les instructions DLMM du pool (SQD `mentionsAccount` ou BigQuery) + les events CPI.
2. Décoder avec `meteora_lp/indexer/decode.py` (IDL `vendor/dlmm-sdk/idls/dlmm.json`).
3. Initialiser `LbPair` depuis `initialize_lb_pair2` (`active_id`, `bin_step`, mints) et les `initialize_bin_array`.
4. Rejouer avec `meteora_lp/indexer/reconstruct.py` depuis l'état vide.
5. Agréger avec `meteora_lp/indexer/aggregate.py` (4 tables + `swaps`).
6. Comparer les réserves/positions à un snapshot on-chain si disponible, sinon valider les invariants et un échantillon manuel.

**Critères de succès** :
- 100 % des swaps et events décodés ; <0,1 % de discriminators inconnus.
- `swap_end_bin_mismatch` < 0,5 % ; `swap_out_mismatch` < 1 %.
- 0 violation d'invariant dur (`negative_reserve`, `supply_mismatch`, `reserve_identity`).
- 288 lignes `pool_state_5m`, `bin_state_5m` non vide, aucune bougie manquante.
- Somme des `volume_in_bin` = `volume` ; somme des `fees_in_bin` = `fees`.
- Positions : somme des shares = supply des bins - unattributed ; aucun négatif.
- Audit manuel de 20 swaps et 5 add/remove contre Solscan/RPC.
- Durée < 30 min sur 8 cœurs pour 1 pool/jour.

Si le pilote passe : 10 pools × 1 jour, puis 150 pools × 28 jours.

---

## 10. Prochaines étapes

1. **Créer le projet GCP** et lancer le **dry run** de la requête février (gratuit). Si > 45 To, basculer sur SQD.
2. **Demander un devis** datastore.sh custom cut février 2025 + snapshots BinArray/Position au 2025-02-01 (voir `DATA_REQUEST_2025.md`).
3. **Demander un devis** Corvus Labs pour les snapshots d'état au 2025-02-01 (LbPair/BinArray/Position) sur les 150 pools.
4. **Exécuter le pilote LIBRA** avec SQD (public) ou BigQuery, sans attendre les devis.
5. **Décider** du périmètre final (150 pools recommandés, 300 en option) selon le coût des snapshots.
6. **Ne pas** acheter datastore.sh full history 2 000 $ sans avoir vérifié que les snapshots d'état sont inclus ou disponibles séparément.
