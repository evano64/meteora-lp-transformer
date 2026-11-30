# AGENT_REPORT — data_gap

Date : 2026-11-19
Agent : `data_gap`
Workspace : `/tmp/opencode/lp_agents/data_gap`
Python : `/home/legrandmonarqque/mg2/bin/python`

---

## 1. Mission et pivot

Mission initiale : documenter le trou de données 2026 et préparer une demande de devis pour un dataset complet 2026 (115 pools, BigQuery/SolArchive/datastore.sh/RPC archive).

**Pivot** : la date n'importe pas pour l'entraînement. Un mois complet de 2025 avec de gros pools DLMM est préférable à un dataset 2026 coûteux et incomplet. La mission a donc été recentrée sur :
1. choisir le meilleur mois 2025 ;
2. construire une liste de 100–300 pools actifs ce mois-là ;
3. estimer événements, stockage, coût BigQuery, temps ;
4. écrire `REAL_DATA_GAP.md` et `DATA_REQUEST_2025.md` ;
5. décrire un pilote 1 pool / 1 jour.

Les livrables 2026 (`REAL_DATA_GAP` 2026, `DATA_REQUEST_2026`) n'ont pas été produits : le pivot les rend obsolètes. Les constats 2026 utiles sont résumés dans `REAL_DATA_GAP.md` §3.

---

## 2. Livrables

| Fichier | Contenu |
|---|---|
| `REAL_DATA_GAP.md` | Trou de données exact par source, décision février 2025, volumes, coûts, trous irréductibles, options, pilote |
| `DATA_REQUEST_2025.md` | Demande de devis précise : périmètre, 300 pools, tables/colonnes, snapshots, format Parquet, contrôles qualité, questions prix/délai |
| `AGENT_REPORT.md` | Ce rapport |
| `runs_agent/feb2025_pool_manifest.json` | Manifeste 300 pools + 150 recommandés, métriques, couverture |
| `runs_agent/feb2025_pools_top300.csv` | Table plate pour le fournisseur |
| `runs_agent/sqd_feb2025/sample_pools.json` | Agrégats bruts de l'échantillon SQD (8 fenêtres, 1 998 pools, 274 242 swaps) |
| `runs_agent/sqd_feb2025/pool_metadata.json` | Métadonnées API Meteora + fallback RPC LbPair |
| `runs_agent/sqd_feb2025/pools_ranked_feb2025.json` | Classement complet des pools |
| `runs_agent/sqd_feb2025/sample_events.py` | Script d'échantillonnage reproductible |
| `runs_agent/sqd_feb2025/analyze_sample.py` | Calcul volume/frais/quote |
| `runs_agent/sqd_feb2025/decode_missing.py` | Décodage LbPair on-chain pour les pools absents de l'API |
| `runs_agent/build_manifest.py` | Construction du manifeste 150/300 |

Aucun fichier de `meteora_lp/` (hors `indexer/` déjà livré par les autres agents), `runs/`, `models/` ou `vendor/` n'a été modifié. Tous les scripts sont dans `runs_agent/`.

---

## 3. Décision : février 2025

| Critère | Janvier | **Février** | Mars |
|---|---|---|---|
| Couverture BigQuery | complète (31 j) | **complète (28 j)** | 31 j – 6 h (fin 2025-03-31 17:42 UTC) |
| Volume DLMM (DefiLlama) | 38,4 Md$ (17–31 janv. seulement) | **19,8 Md$ (mois complet)** | 12,0 Md$ |
| Régimes | pré-mania + TRUMP/MELANIA + post | normal + LIBRA + reprise/déclin | déclin, faible volume |
| Coût scan (est.) | le plus élevé | **le plus faible des mois complets** | moyen |
| Qualité | complète | **complète** | tronquée |

Février est retenu. Janvier est le second choix si deux mois sont budgétés (stress-test mania). Mars est écarté.

---

## 4. Ce qui est vérifié

| Fait | Preuve |
|---|---|
| SolArchive ne couvre pas février 2025 | Le README revendique 2020→present, mais le listing réel ne contient que 477 jours de `txs/` : 2020-10 → 2021-12 et 2025-11-01 → 2025-12-05. |
| SolArchive = 8,72 To | Fiche Hugging Face. |
| BigQuery public s'arrête au 2025-03-31 17:42:02 UTC | Forum Google Developer + article de référence. Non requêté ici (pas de credentials). |
| L'API Meteora ne donne pas l'historique février 2025 | `volume/history` et `ohlcv` renvoient 0/sporadique avant septembre 2025 (testé sur TRUMP-USDC, MELANIA-USDC, LIBRA-SOL, Fartcoin-SOL, SOL-USDC). |
| SQD Portal lit février 2025 | 8 fenêtres, 3 577 slots, 274 242 swaps décodés, 1 998 pools ; les rares payloads non reconnus sont ignorés et comptés séparément. |
| 198 pools absents de l'API Meteora ont été décodés on-chain | `getMultipleAccounts` + `decode_account_data("LbPair")` : mints, bin_step, active_id ; 0 pool sans métadonnées dans l'échantillon. |
| datastore.sh : feb. 2025 = full history 2 000 $ ou devis | Page dataset : latest month 200 $, 6 mois 500 $, 12 mois 1 000 $, full 2 000 $. |
| datastore.sh ne fournit pas d'état de comptes | 79 tables = 55 instructions + 24 events ; aucune table LbPair/BinArray/Position. |
| Helius historical accounts ≥ sept. 2026 ; Alchemy ≥ juil. 2025 | Docs officielles. Inutilisables pour février 2025. |
| Corvus Labs revendique l'historique comptes depuis genesis | Docs Corvus ; à chiffrer et vérifier. |

---

## 5. Chiffres clés

### 5.1 Échantillon et liste

| Métrique | Valeur |
|---|---:|
| Fenêtres SQD | 8 × ~450 slots |
| Slots échantillonnés | 3 577 / 6 094 847 (0,059 %) |
| Pools vus | 1 998 |
| Swaps décodés | 274 242 |
| Extrapolation mensuelle | ×1 704 |
| Swaps/mois estimés (tous pools) | ~467 M |
| Pools recommandés | 150 |
| Swaps/mois (150 pools) | ~361 M |
| Volume/mois (150 pools) | 18,64 Md$ (94,0 % du total) |
| Pools liste complète | 300 |
| Swaps/mois (300 pools) | ~389 M |
| Volume/mois (300 pools) | 18,93 Md$ (95,5 %) |
| Bin steps (150 pools) | 100 : 41, 20 : 20, 80 : 16, 125 : 13, 250 : 12, autres : 48 |
| Quotes (150 pools) | SOL : 138, USDC : 12 |

### 5.2 Stockage Parquet estimé

| Table | 150 pools | 300 pools |
|---|---:|---:|
| `swaps` | ~21,5 Go | ~23,1 Go |
| `bin_state_5m` | ~16,9 Go (562 M lignes) | ~33,7 Go (1 125 M lignes) |
| `pool_state_5m` | ~0,05 Go | ~0,1 Go |
| `liquidity_events` | ~0,3 Go | ~0,35 Go |
| `positions` | ~0,1 Go | ~0,2 Go |
| **Total** | **~39 Go** | **~57–63 Go** |
| Export brut BigQuery temporaire | ~20–40 Go | ~20–40 Go |

Hypothèses : 465 bins non vides/pool (médiane du dataset 2026), 8 064 bougies de 5 min sur 28 j, zstd, 30 octets/ligne `bin_state_5m`, 60 octets/ligne swap.

### 5.3 Coût BigQuery estimé

| Scénario | Partition février | Coût (6,25 $/To, 1 To gratuit) |
|---|---:|---:|
| Bas | 8 To | ~44 $ |
| Central | 20 To | ~119 $ |
| Haut | 35 To | ~212 $ |
| Plafond crédit 300 $ | ~48 To | ~294 $ |

**Le dry run est obligatoire et gratuit.** La table `Instructions` fait ~510 To (rapport public) ; un `SELECT * LIMIT 1M` a déjà coûté ~10 000 $.

### 5.4 Temps

| Étape | Estimation |
|---|---|
| Dry run | < 1 min |
| Export BigQuery | 10–60 min |
| Téléchargement | 10–40 min |
| Décodage 361 M swaps + 6 M events (16 cœurs) | 1–4 h |
| Reconstruction 150 pools × 28 j | 2–8 h |
| Agrégation Parquet | 1–3 h |
| **Total** | **~1 jour machine** |

---

## 6. Incertitudes

1. **La liste des pools n'est pas issue de BigQuery.** Faute de credentials GCP, elle vient d'un échantillon SQD de 0,059 % du mois. Le classement des 150 premiers est robuste (94 % du volume), mais les rangs 100–300 peuvent bouger de quelques places. La requête BigQuery exacte est fournie dans `DATA_REQUEST_2025.md` §7.1.
2. **Le volume par pool est une estimation ±2×.** Il est ancré sur le total DefiLlama (19,8 Md$), mais la répartition par pool vient de 8 fenêtres de 3 minutes. Les pools actifs uniquement hors fenêtres sont sous-estimés.
3. **Le nombre de swaps/mois est extrapolé linéairement.** L'échantillon est concentré sur 8 fenêtres, pas sur 28 jours pleins. Incertitude ~2×.
4. **Le coût BigQuery est une fourchette.** La taille de la partition février 2025 n'est pas mesurée. Le dry run donnera le chiffre exact. Si > 45 To, basculer sur SQD.
5. **L'état initial des bins n'est pas résolu.** Pour les pools créés avant février, il faut un snapshot au 2025-02-01 (Corvus/datastore custom) ou un replay depuis la création. Sans cela, le dataset n'est exact que pour les pools créés en février (LIBRA, Fullsend, pep, Duo, SSE…).
6. **Les prix USD des memecoins manquent.** Seuls SOL/USDC/USDT sont valorisables gratuitement. Les pools quotés en token exotique n'ont pas d'USD.
7. **Les frais par bin sont approximés.** Le total par swap est exact, la répartition par bin est proportionnelle (limite du reconstructeur).
8. **Les doublons datastore.sh (7–10 %) et les reorgs** ne sont pas encore traités dans le pipeline ; les contrôles qualité sont spécifiés mais pas exécutés.

---

## 7. Recommandation

1. **Mois** : février 2025.
2. **Périmètre** : 150 pools recommandés (94 % du volume, ~361 M swaps, ~39 Go Parquet). 300 pools en option (~389 M swaps, ~57–63 Go).
3. **Acquisition** :
   - **Pilote** : LIBRA-SOL `13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD`, 2025-02-15, via SQD public (gratuit). Replay depuis la création du pool (2025-02-14 22:17 UTC), donc pas de snapshot nécessaire.
   - **Dataset complet** : BigQuery public, un scan de février, dry run d'abord. Si le dry run < 45 To, coût ~44–212 $, couvert par le crédit GCP de 300 $.
   - **Fallback** : SQD Starter + extension 250 Go (~198 $) ou Growth (499 $) si BigQuery est trop cher ou inaccessible.
   - **datastore.sh** : ne pas acheter full history 2 000 $ sans snapshots d'état. Demander un cut custom février + snapshots ; si < ~300 $, c'est une bonne option.
   - **Corvus Labs** : demander un devis pour les snapshots LbPair/BinArray/Position au 2025-02-01. C'est la seule piste crédible pour l'état initial des pools anciens.
4. **Ne pas** utiliser SolArchive pour février 2025 : il n'a pas les données.
5. **Ne pas** lancer de `SELECT *` sur BigQuery sans dry run.

---

## 8. Pilote 1 pool / 1 jour

**Pool** : LIBRA-SOL `13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD` (créé 2025-02-14 22:17 UTC, `bin_step=20`).
**Jour** : 2025-02-15 00:00 → 2025-02-16 00:00 UTC.
**Replay** : 2025-02-14 22:17 → 2025-02-16 00:00 UTC (état initial vide).

**Chaîne** : SQD/BigQuery → `meteora_lp/indexer/decode.py` → `reconstruct.py` → `aggregate.py` → 4 tables + `swaps`.

**Critères de succès** :
- 100 % des swaps/events décodés ; <0,1 % de discriminators inconnus.
- `swap_end_bin_mismatch` < 0,5 % ; `swap_out_mismatch` < 1 %.
- 0 violation d'invariant dur.
- 288 lignes `pool_state_5m`, `bin_state_5m` non vide, aucune bougie manquante.
- Somme `volume_in_bin` = `volume` ; somme `fees_in_bin` = `fees`.
- Audit manuel de 20 swaps + 5 add/remove contre Solscan/RPC.
- Durée < 30 min sur 8 cœurs pour 1 pool/jour.

Si succès : 10 pools × 1 jour, puis 150 pools × 28 jours.

---

## 9. Limites de ce travail

- **Pas de credentials GCP** : BigQuery n'a pas été requêté ; les coûts sont des estimations, pas des mesures.
- **Pas de test end-to-end** sur un mois réel : le pipeline `decode → reconstruct → aggregate` est validé par les agents précédents sur des fixtures, pas sur 361 M de swaps.
- **Pas de snapshots d'état** : le trou principal reste ouvert.
- **Pas de modification du code coeur** : les scripts sont dans `runs_agent/`, conformément à la consigne.
- **Les adresses de la table top 20** sont exactes (extraites du manifeste) ; la source de vérité reste le CSV.
- **Pas de promesse de prix** : les montants datastore.sh/SQD/BigQuery sont indicatifs et à confirmer.

---

## 10. Prochaines actions concrètes

1. Créer le projet GCP et lancer le **dry run** de la requête février (`DATA_REQUEST_2025.md` §7.1).
2. Lancer le **pilote LIBRA** avec SQD public (pas besoin d'attendre GCP).
3. Envoyer `DATA_REQUEST_2025.md` à datastore.sh et à Corvus Labs (snapshots).
4. Décider 150 vs 300 pools selon le prix des snapshots et l'espace disque.
5. Si BigQuery > 45 To : basculer sur SQD Starter+extension ou Growth.
6. Mettre à jour `runs_agent/feb2025_pool_manifest.json` avec les comptes exacts BigQuery une fois le dry run/export fait.
