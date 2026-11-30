# Plan donnees reelles (indexeur) — remplacer le champ moyen

## Verdict

Oui : le vrai levier n'est pas un generateur synthetique de plus, c'est un **dataset historique exact par bin**. Il existe maintenant un fournisseur qui a les tables qu'il faut.

Mais il y a deux budgets distincts :

- **Donnees** : paiement en USDC/SOL (pas avec le credit Google Cloud).
- **Compute** : les 300 $ Google Cloud servent au GPU/stockage, pas a acheter les donnees.

## Fournisseurs

| Source | Prix | Ce qu'on a | Ce qui manque |
|---|---|---|---|
| API Meteora publique | gratuit | OHLCV, volume, infos pool, historique par position (add/remove/claim) | pas de bin id, pas de positions fermees, pas de swaps par bin |
| Bitquery datastore | 150 $ / mois | 2 tables Parquet, trades + pool events, 146 colonnes | la table pools n'a pas de bin id explicite ; insuffisant pour reconstruire les parts par bin |
| **datastore.sh Meteora DLMM** | **200 $ / mois** | **79 tables** : initialize_position (lower_bin_id/width), add_liquidity (bin_array_lower/upper, bin_liquidity_dist), remove_liquidity, swap_event (start/end_bin, amount_in/out, fee, protocol_fee), rebalancing_event, claim_fee_event, position_create/close, limit orders | fenetre "latest month" seulement ; il faut un cut custom pour les vieux pools |
| NoLimitNodes | sur devis | flux temps reel par bin, add/remove avec distribution | pas d'historique complet garanti |
| Helius (backfill) | credits RPC | toutes les transactions brutes, parser maison | volume/credits eleves, beaucoup de dev |

**Recommandation : datastore.sh latest month, 200 $.** C'est le seul qui donne les bins, les ranges, les swaps et les rebalances dans des tables typees. Le Bitquery a 150 $ est moins cher mais ne permet pas la reconstruction exacte par bin.

## Couverture de la fenetre "latest month"

La fenetre actuelle : **18 oct 2026 -> 18 nov 2026** (31 jours).

- **Pools crees dans la fenetre** : GTA6 (29 oct), mihao (10 nov), DacityCoin (24 oct) -> replay exact depuis la creation.
- **TTWO** : cree le 15 oct, 3 jours avant la fenetre -> il manque l'etat initial au 18 oct.
- **Vieux pools** : SPCX, cbBTC, STONK, HYPE, MET, ANTHROPIC -> leurs fenetres de benchmark sont en juin/septembre/octobre, hors fenetre. Il faut un **cut custom** pour leurs fenetres, ou le full history (2000 $).

Pour les 10 tokens du benchmark, le latest month ne suffit donc pas a lui seul. Deux options :

1. **Latest month (200 $)** : dataset exact de tous les pools recents, dont GTA6/mihao/Dacity/TTWO ; valide le modele sur 4-5 des 10.
2. **Custom cut** pour les 5-6 vieux tokens (leurs fenetres de 7 jours) : demander un devis a datastore.sh. C'est probablement beaucoup moins cher que le full history 2000 $.

Le full history 2000 $ n'est pas dans le budget.

## Attention : credit Google Cloud

Le credit de 300 $ sur `evan.lemore@epitech.eu` est un credit **Google Cloud**. Il ne paie pas datastore.sh (USDC/SOL). Il paie :

- une VM GPU L4 spot (~0,25-0,60 $/h) ;
- le stockage GCS ;
- eventuellement BigQuery (mais pas les donnees Meteora decodees).

Donc si tu n'as que les 300 $ GCP, tu ne peux pas acheter les 200 $ de donnees. Il faut soit :

- 200 $ cash/crypto en plus pour datastore.sh ;
- ou rester sur les samples gratuits + collecte forward ;
- ou Bitquery 150 $ (mais pas de bins).

## Pipeline de reconstruction

1. Telecharger les **79 samples gratuits** (deja fait : `runs/datastore_meteora_samples/`, 2,2 Mo, 100 lignes/table) et verifier les schemas.
2. Construire le parser :
   - `initialize_position` : lower_bin_id, width ;
   - `add_liquidity` / `add_liquidity_by_weight` / events : range, distribution par bin, amounts, active_bin_id ;
   - `remove_liquidity` / events : bin_liquidity_removal, amounts ;
   - `swap_event` / `swap2_evt_event` : start_bin_id, end_bin_id, amount_in/out, fees ;
   - `rebalancing_event` : old/new min/max, withdrawn/added ;
   - `claim_fee_event`, `position_create/close`, `initialize_bin_array`, `lb_pair_create`.
3. Joindre instructions et events sur `(sig, ix_path)`.
4. Rejouer avec le moteur DLMM exact (deja valide on-chain) depuis la creation du pool. Pour les vieux pools, partir d'un snapshot au debut de la fenetre ou faire un replay backward depuis l'etat actuel.
5. Gerer les **limit orders** : GTA6 est `function_type=2` ; le moteur actuel ne les modelise pas. Les tables `place_limit_order`/`cancel_limit_order` sont dans le dataset ; il faut soit les implementer, soit exclure cette liquidite (et le dire).
6. Produire des snapshots 5 min (ou par swap) avec la vraie part de frais par bin, puis remplacer le modele champ moyen.

## Budget recommande

| Poste | Cout |
|---|---|
| datastore.sh latest month | 200 $ (USDC/SOL) |
| GCP L4 spot, ~20-40 h | 10-25 $ |
| Stockage GCS 200 Go | ~8 $/mois |
| Custom cut vieux pools | devis a demander |
| Total (hors custom) | ~210-235 $ |

Le credit GCP de 300 $ couvre largement le compute ; les 200 $ de donnees sont le seul vrai cout cash.

## Prochaines etapes

1. **Gratuit** : finir le parser sur les samples et verifier qu'on reconstruit un pool.
2. **Devis** : demander a datastore.sh un custom cut pour les 10 tokens (fenetres post-ATH) et verifier le prix ; si <200 $, combiner avec le latest month.
3. **Achat** : latest month 200 $ si le budget cash est la ; sinon rester sur les samples/forward.
4. **GCP** : louer un L4 spot seulement pour le training, pas pour les donnees.
5. **Benchmark exact** : remplacer le meanfield par les frais reels par bin ; c'est le seul moyen de valider le edge en dollars.

## Conclusion

Oui, on peut generer le vrai dataset — mais pas avec les 300 $ Google Cloud seuls. Le bon achat est **datastore.sh latest month a 200 $ en USDC/SOL**, et les 300 $ GCP servent au GPU. Si tu peux mettre 200 $ de cash/crypto, c'est la meilleure direction ; sinon, on reste sur les samples gratuits et la collecte forward, et on ne paie pas.

## Custom cut : demande a envoyer

Le latest month (200 $) couvre les pools recents, mais pas les fenetres anciennes. Pour les 10 tokens du benchmark, voici les pools et fenetres a demander :

| Token | Pool | ATH | Fenetre benchmark | Couvert par latest month ? |
|---|---|---|---|---|
| TTWO-SOL | `7qZPiJ2Lvwh9DV9gUBH2EwConBE3RUrAvGRjpN8vTjtT` | 2026-11-16 | 2026-11-16 -> 2026-11-18 | partiel (creation avant) |
| GTA6-SOL | `5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv` | 2026-10-29 | 2026-10-29 -> 2026-11-05 | oui (creation dans la fenetre) |
| mihao-SOL | `92iqiEu5XADScMugFLSjaQUqS1uAKWeCsstNuJo35Cbs` | 2026-11-11 | 2026-11-11 -> 2026-11-18 | oui (creation dans la fenetre) |
| SPCX-SOL | `3h9GhSUzozu2eRQ9MCLCeHWYshywm4mqbzPtz2h1zGMF` | 2026-06-16 | 2026-06-16 -> 2026-06-23 | non (fenetre ancienne) |
| DacityCoin-SOL | `EDaiLFduGDWR3VJuCBxGxJZiYnFbz5QAXTRnMVttBSP1` | 2026-11-18 | 2026-11-18 -> 2026-11-18 | oui (creation dans la fenetre) |
| cbBTC-SOL | `HDhWhQCBrSh9xNWmNtsTi86eWj3yCoEiaRodjgNydo1b` | 2026-06-06 | 2026-06-06 -> 2026-06-13 | non (fenetre ancienne) |
| HYPE-SOL | `81GpCm4d13y8TozYtThabuSCLQN2o3bbrvDogXFPn8sA` | 2026-06-04 | 2026-06-04 -> 2026-06-11 | non (fenetre ancienne) |
| STONK-SOL | `zxTpi4BtaWX3mgdAPoezkMD1hxx8CdeCfrqXMWvSCLX` | 2026-09-21 | 2026-09-21 -> 2026-09-28 | non (fenetre ancienne) |
| MET-SOL | `GYqytuXSiX3GaPuCkLMY4jeRR3mAtyAuQqhD32d45g5y` | 2026-10-08 | 2026-10-08 -> 2026-10-15 | non (fenetre ancienne) |
| ANTHROPIC-SOL | `Bnoev1Gp1o247d7zTwSbznRwqjkRmbrx3R6Qt4P16YbQ` | 2026-11-16 | 2026-11-16 -> 2026-11-18 | partiel (creation avant) |


Demander un devis avec deux options :

- **Option A (exacte)** : tous les events du **pool creation -> window_end** pour chaque vieux pool, afin de reconstruire l'etat initial.
- **Option B (moins cher si disponible)** : un **snapshot des comptes LbPair / BinArray / Position au window_start**, puis les events window_start -> window_end. C'est la seule facon de rendre le custom cut petit pour les vieux pools.

Priorite : acheter d'abord le latest month (200 $) pour GTA6/mihao/Dacity/TTWO/ANTHROPIC, puis demander le devis custom pour SPCX/cbBTC/STONK/HYPE/MET.

## Pourquoi GTA6 est le bon test (et pourquoi le RPC brut ne suffit pas)

Mesure sur le pool GTA6 : **1 000 signatures en 298 secondes** (5 minutes). Sur 20,2 jours, cela fait environ **5,8 millions de transactions** (et encore plus d'events, car une transaction peut contenir plusieurs swaps/add/remove). Un backfill `getSignaturesForAddress` + `getTransaction` sur 5,8 M de transactions via RPC public est irrealiste. C'est exactement le cas d'usage des tables decodees de datastore.sh.

GTA6 a ete cree le **29 octobre 2026** ; le latest month (18 oct -> 18 nov) contient donc **toute sa vie**. C'est le token ideal pour un test exact.

## Test gratuit deja fait (snapshot actuel)

On a deja le snapshot on-chain actuel (`runs/gta6_bins.json`, 1 758 bins, ~1 196 SOL) et le chart 5 min. Le backtest "champ moyen" sur GTA6 donne :

- v5_hard : 4 549 $ ;
- hard50 : 2 744 $ ;
- stage1 general : 1 971 $ ;
- HODL : 74 $.

Mais c'est un snapshot **statique** : on connait la liquidite actuelle, pas celle de chaque instant. Pour le test exact, il faut les evenements add/remove/swap par bin.

## Demande custom cut GTA6 (pilote)

Demander a datastore.sh un cut **GTA6 seulement** :

- pool : `5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv` ;
- periode : 2026-10-29 14:55 UTC -> 2026-11-18 20:05 UTC ;
- tables : toutes les tables DLMM (initialize_position, add/remove liquidity, swap events, rebalance, claim fee, position create/close, limit orders) ;
- option : snapshot des comptes LbPair/BinArray/Position au debut + events de la periode.

Si le prix est < ~100 $, c'est le meilleur premier achat : on valide le replay exact sur GTA6 avant de payer le latest month complet (200 $) ou un custom pour les 10.
