# Manifeste des 4 000 pools — novembre 2024 → mars 2025

Statut : **manifeste final v1**, basé sur 38 fenêtres SQD réussies sur 39
(une fenêtre du 18 mars 2025 a échoué après retries).

## Pourquoi cette étape

Le pipeline a besoin d'une liste fermée de pools avant de récupérer des
signatures. C'est le seul travail externe : une fois les adresses fixées, on
peut demander leurs signatures puis récupérer les transactions depuis
Old Faithful.

## Sources

| Source | Contenu | Volume |
|---|---|---:|
| API Meteora DLMM | tous les pools, métadonnées, TVL, volume cumulé | 133 632 pools uniques |
| Filtre date | pools créés avant 2025-04-01 | 62 569 |
| SQD Portal | 38 fenêtres de 450 slots sur nov. 2024 → mars 2025 | 6 641 pools vus |
| Échantillon février 2025 | top 300 pools avec volume/swap estimés | 300 |

L'API Meteora renvoie 137 423 lignes mais 133 632 pools uniques : le tri
`tvl:desc` bouge pendant le téléchargement, ce qui crée des doublons et quelques
oublis de faible TVL. Les 300 pools de février 2025 sont tous présents.

## Règles de sélection

- fenêtre : 2024-11-01 → 2025-03-31 ;
- 4 000 pools ;
- **maximum 2 pools par token** (par adresse de mint, pas par symbole) ;
- priorité à l'activité : estimation février 2025 si connue, sinon échantillon
  5 mois, sinon volume cumulé API ;
- priorité aux pools créés dans la fenêtre pour l'état initial ;
- limiter les pools antérieurs à novembre 2024 à **10 %** (400 pools), car ils
  demandent un replay depuis leur création ou un snapshot.

## Résultat final

| Métrique | Valeur |
|---|---:|
| Pools sélectionnés | **4 000** |
| Tokens distincts | **2 651** |
| Pools créés dans la fenêtre | **3 600** |
| Pools antérieurs (replay/snapshot) | **400** |
| Pools vus actifs dans SQD | **2 889** |
| Top pools février 2025 conservés | 178 / 300 |
| Max pools par token | **2** |
| Erreurs de validation | **0** |

Les 122 pools de février non conservés sont presque tous des doublons du même
token ; la règle « max 2 par token » les élimine volontairement.

## Couverture

| Métrique | Couverture |
|---|---:|
| Volume février 2025 (top 300) | **78,0 %** |
| Swaps février 2025 (top 300) | **66,7 %** |
| Swaps échantillonnés SQD | **75,1 %** |

La couverture volume n'est pas 94 % parce que le top 150 contient plusieurs
pools du même token (LIBRA, TRUMP, Fartcoin, etc.). La règle max 2 garde les
deux meilleurs pools par token et élimine les doublons. Le modèle gagne en
diversité de tokens, pas en volume brut.

## Répartition

| Quote | Pools |
|---|---:|
| SOL | 3 516 |
| USDC | 298 |
| USDT | 13 |
| Autres | 173 |

| Bin step | Pools |
|---|---:|
| 100 | ~1 400 |
| 250 | ~600 |
| 80 | ~430 |
| 125 | ~430 |
| 200 | ~425 |
| 400 | ~340 |
| Autres | ~375 |

## État initial

- **3 600 pools** : créés dans la fenêtre → état initial vide, pas de replay.
- **400 pools** : antérieurs à novembre 2024 → replay depuis la création ou
  snapshot Corvus. Ils incluent les principaux pools anciens (Fartcoin, BONK,
  JUP, JLP, SOL-USDC, etc.).

## Fichiers

- `runs/data_2025/pool_manifest_4000.json` — manifeste final.
- `runs/data_2025/pool_manifest_4000.csv` — version tableur.
- `runs/data_2025/pool_manifest_4000_summary.json` — résumé.
- `runs/data_2025/meteora_api/meteora_all_pools.jsonl` — universe API.
- `runs/data_2025/window_activity/pool_activity.json` — activité SQD.

Scripts :

- `scripts/fetch_meteora_pools.py`
- `scripts/sample_pool_activity.py`
- `scripts/build_pool_manifest.py`
- `scripts/check_pool_manifest.py`

## Limites

- L'échantillon SQD ne couvre que ~0,05 % des slots ; il peut manquer des pools
  peu actifs. Le remplissage API utilise le volume cumulé comme proxy.
- Une fenêtre SQD du 18 mars 2025 a échoué ; l'impact est faible.
- Les métriques API sont actuelles (2026), pas historiques. Le classement des
  pools non échantillonnés est donc approximatif.
- Le SQD public est fortement rate-limité depuis octobre 2026 ; l'échantillon
  a pris 15 minutes au lieu de quelques minutes.
- Le manifeste final devra être validé par le pilote LIBRA.

## Prochaine étape

1. Récupérer les signatures des 4 000 pools pour la fenêtre.
2. Lancer le pilote LIBRA 1 pool / 1 heure, puis 1 jour.
3. Mesurer la taille réelle par pool et ajuster l'estimateur 4 To.
4. Traiter les 400 pools anciens : replay depuis création ou snapshot.

La liste des signatures est le vrai travail externe. Elle peut venir :

- d'un RPC archive avec `getSignaturesForAddress` ;
- de SQD avec le filtre `mentionsAccount` (mais le plan public est rate-limité) ;
- de BigQuery public pour une extraction ciblée.

Le corps des transactions vient ensuite d'Old Faithful via `sig_to_cid` +
`cid_to_offset_and_size`, sans télécharger les CAR complets.
