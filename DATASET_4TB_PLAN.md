# Plan dataset exact 3,6 TiB

Objectif : construire le dataset exact le plus riche possible dans **3,6 TiB utiles**
(HDD Toshiba 4 To),
avec **4 000 pools Meteora x 5 mois** (novembre 2024 -> mars 2025),
en **full 5 min**, et le plus de detail possible.

Decision de selection :

- **4 000 pools** ;
- **5 mois** : 2024-11-01 -> 2025-03-31 ;
- **maximum 2 pools par token** ;
- priorite aux tokens distincts et aux pools actifs ;
- filtres volume/TVL/frais/age ;
- **pas de 1 min pour l'instant** ;
- fenetre choisie pour couvrir la mania de fin 2024, le choc LIBRA et
  plusieurs regimes.

## Pourquoi 4 000 x 5 mois

A nombre de pool-mois egal, **4 000 x 5** est plus diversifie que
**2 000 x 10** :

- plus de tokens distincts ;
- plus de bin steps, fee tiers et comportements ;
- moins de risque de sur-apprendre un token ;
- 5 mois suffisent a voir plusieurs regimes macro.

Objectif realiste : **1 500–2 500 tokens distincts** sur 4 000 pools.

## Regle de completude

Un pool est inclus seulement si :

- il a ete cree dans la fenetre (etat initial vide), ou
- on a tous ses evenements depuis sa creation et on peut rejouer son etat ;
- tous les swaps/add/remove/claim/position/bin arrays sont presents ;
- les doublons sont supprimes ;
- les limit orders sont decodes, ou le pool est exclu ;
- la reconstruction est validee contre un etat connu.

## Schema cible

### `pool_state_5m`

timestamp, pool, open, high, low, close, volume, fees, active_bin,
reserve_x, reserve_y, tvl, price, tx_count, unique_traders.

### `bin_state_5m`

timestamp, pool, bin_id, amount_x, amount_y, supply, volume_in_bin,
fees_in_bin, is_active.

On stocke les bins **avec liquidite** (supply > 0), pas les 46 000 bins
potentiels de chaque pool.

### `liquidity_events`

timestamp, pool, position, owner, type(add/remove/claim),
lower_bin, upper_bin, amount_x, amount_y, shares, fees.

### `positions`

position, pool, owner, lower_bin, upper_bin, liquidity, opened_at, closed_at.

### `swaps_raw`

signature, slot, timestamp, pool, user, amount_in, amount_out,
bin_start, bin_end, fee, active_bin_after.

Avec l'estimateur actuel, on peut conserver les swaps bruts pour **tous**
les pools, pas seulement le top 150.

### `metadata`

pool, token mints, decimals, bin_step, fee tier, creation, function_type.

## Capacite estimee

Estimateur : `scripts/estimate_dataset_capacity.py`.

Hypotheses :

- 4 000 pools, 5 mois ;
- 467 M swaps/mois (estimation fevrier 2025) ;
- bins avec liquidite : ~465 pour le top 150, ~150 pour les 350 suivants,
  ~50 pour les 1 000 suivants, ~15 pour la longue traine ;
- tous les swaps bruts conserves ;
- 10 % de marge de compression/metadonnees.

| Composant | Bas | Central | Haut |
|---|---:|---:|---:|
| `bin_state_5m` | 181 Go | 317 Go | 544 Go |
| `pool_state_5m` | 10 Go | 16 Go | 24 Go |
| `liquidity_events` | 10 Go | 16 Go | 23 Go |
| `positions` | 2 Go | 3 Go | 5 Go |
| `swaps_raw` | 164 Go | 257 Go | 421 Go |
| **Total + 10 %** | **404 Go** | **669 Go** | **1,12 To** |

Conclusion : **4 000 x 5 mois tient largement dans 3,6 TiB**, meme en version
haute. Il reste **~2,5 TiB de marge**.

Cette marge permet :

- de conserver tous les swaps bruts ;
- de garder tous les bins avec liquidite ;
- de faire une copie de validation ;
- d'etendre ensuite a 10 mois (~1,3 To central) si le pilote confirme les
  debits.

## Options dans 3,6 TiB

| Option | Pools | Duree | Detail | Taille centrale | Verdict |
|---|---:|---:|---|---:|---|
| **A** | **4 000** | **5 mois** | **5 min + swaps bruts** | **~0,7 To** | **recommande** |
| B | 4 000 | 10 mois | 5 min + swaps bruts | ~1,3 To | possible, plus d'histoire |
| C | 6 000 | 5 mois | 5 min + swaps bruts | ~1,0 To | plus de tokens, plus de bruit |
| D | 2 000 | 12 mois | 5 min + swaps bruts | ~1,0 To | moins de diversite |
| E | 4 000 | 5 mois | 5 min + 1 min top 150 | ~2,5 To | si besoin d'execution fine |

On garde **A** comme cible. Les autres options servent de marge de
discussion apres le pilote.

## Pourquoi pas 1 min maintenant

Plus de resolution peut aider pour :

- l'execution et le timing ;
- le calcul exact des frais/IL ;
- les retournements rapides.

Mais :

- 5x plus de lignes ;
- 5x plus de decisions si le modele decide en 1 min ;
- plus de bruit et de barres a volume nul ;
- risque de sur-apprentissage microstructure ;
- il faut retrainer et revalider.

**Decision** : modele principal en **5 min**. Le 1 min pourra servir plus tard
a un specialiste d'execution sur le top 150 pools, pas au dataset principal.

## Acquisition directe

On n'utilise **pas** datastore.sh pour le dataset.

Architecture :

- Old Faithful expose les CAR et index en HTTP (`files.old-faithful.net`) ;
- on lit les transactions a la demande avec `sig_to_cid` +
  `cid_to_offset_and_size` ;
- les signatures par pool viennent d'un RPC archive, de SQD ou d'une
  requete BigQuery limitee au manifeste ;
- l'index `gsfa` (adresse -> signatures) est local uniquement : on ne
  l'utilise pas ;
- le buffer de 30–50 Go est sur le SSD systeme ;
- le dataset final est ecrit sur le HDD Toshiba 3,6 TiB (`/data/meteora`).

BigQuery et SQD ne servent qu'a **selectionner les pools** et, si besoin,
a recuperer la liste des signatures. Le corps des transactions vient de
l'archive Old Faithful.

## Selection des pools

Regles :

1. Fenetre : 2024-11-01 -> 2025-03-31.
2. Exclure les pools sans activite suffisante.
3. Exclure les pools dont l'etat initial n'est pas reconstructible.
4. Trier par volume/activite.
5. **Maximum 2 pools par token**.
6. Completer avec des tokens distincts pour atteindre 4 000 pools.
7. Verifier la couverture : volume, TVL, nombre de tokens, bin steps.

Le manifeste final doit contenir, par pool :

- pool, token_x, token_y, bin_step, quote ;
- created_at, TVL, volume estime, swaps estimes ;
- nb de bins estimes ;
- statut d'etat initial (vide / replay / snapshot / exclu) ;
- taille estimee.

## Validation

- somme volumes/frais par bin = pool ;
- reserves/supply non negatives ;
- active bin coherent ;
- comparaison a l'API 5 min ;
- snapshots RPC aleatoires ;
- checksums Parquet ;
- taux de mismatch < seuils documentes ;
- tests de non-regression sur 1 pool / 1 jour.

## Prochaines etapes

1. HDD deja formate/monte : `/data/meteora`, ext4, 3,6 TiB.
2. Mesurer le debit Wi-Fi reel.
3. Construire le manifeste des 4 000 pools (max 2 pools/token).
4. Lancer le pilote LIBRA 1 pool / 1 jour.
5. Mesurer la taille reelle par pool et remplacer les hypotheses de
   l'estimateur.
6. Etendre a 10 pools, puis lancer les 4 000 pools par lots.
7. Valider, compacter, produire le manifeste final.

Si l'estimateur reel depasse 3,8 To :

- reduire a 3 000 pools ;
- ou reduire a 4 mois ;
- ou exclure les pools a faible activite ;
- ou limiter les swaps bruts aux pools les plus actifs.
