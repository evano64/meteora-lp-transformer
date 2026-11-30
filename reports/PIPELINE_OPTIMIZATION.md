# Optimisation du pipeline — fetch par bloc

Statut : **optimisation terminée et mesurée**.

Objectif : remplacer le fetch transaction par transaction par un fetch
**un bloc = une requête**, puis décoder toutes les transactions cibles du bloc.

## Avant optimisation

Test sur 12 transactions LIBRA, 4 workers, `getTransaction` :

```text
1,13 tx/s
2,5–4,6 s par transaction
```

Chaque `getTransaction` refetch le bloc complet depuis le CAR distant.

## Après optimisation

Principe :

```text
signatures groupées par slot
→ un seul getBlock par slot
→ décodage de toutes les transactions cibles du bloc
```

Index `cid_to_offset_and_size` et `slot_to_cid` téléchargés en local.
CAR toujours en HTTP distant, lu par Range requests.

### Résultats

| Workers | Slots | Tx cibles | Events | Erreurs | Durée | Slots/s | Tx/s | Mo/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 100 | 502 | 411 | 0 | 15,1 s | 6,61 | 33,2 | 34,3 |
| 8 | 200 | 990 | 886 | 0 | 19,2 s | 10,43 | 51,7 | 54,3 |
| 16 | 400 | 2 023 | 1 822 | 0 | 27,2 s | 14,72 | 74,4 | 77,3 |
| 32 | 600 | 2 837 | 2 566 | 2 | 44,3 s | 13,55 | 63,9 | 71,5 |

**Optimum : 16 workers.**

Avec 16 workers, le vrai run sur les 5 000 signatures LIBRA :

```text
1 288 slots
5 000 signatures cibles
4 971 transactions matchées (99,4 %)
5 342 events décodés
5 erreurs
6,81 Go de blocs lus
91,3 s
14,1 slots/s
54,5 tx/s
74,6 Mo/s
```

C'est **48× plus rapide** que le fetch transaction par transaction.

Contenu réellement décodé :

| Event | Nombre |
|---|---:|
| swap | 2 258 |
| claim_fee | 699 |
| add_liquidity | 613 |
| position_create | 556 |
| remove_liquidity | 500 |
| position_close | 477 |
| composition_fee | 239 |
| **Total** | **5 342** |

3 233 signatures uniques, 56 pools touchés (LIBRA et pools secondaires dans les
mêmes transactions). Le pipeline décode donc bien tout le cycle de liquidité,
pas seulement les swaps.

## Ce que ça implique pour LIBRA

LIBRA ≈ 25–40 M transactions sur 46 jours.

À 54–74 tx/s :

```text
25 M / 54 = 463 000 s ≈ 5,4 jours
40 M / 54 = 741 000 s ≈ 8,6 jours
```

Donc **5–9 jours** pour LIBRA complète, rien que pour le fetch/décodage des
blocs.

Le volume de blocs est le vrai coût : 5 000 transactions ont nécessité 6,8 Go,
soit **1,36 Mo de bloc par transaction cible**. Pour 25–40 M transactions,
cela représente **34–54 To de blocs lus**. C'est du streaming, pas du stockage :
le buffer SSD et le HDD ne gardent que les events et les agrégats.

## Pour les 4 000 pools

Le coût par pool est mauvais si on traite une pool isolée : on télécharge tout
le bloc pour 1–4 transactions.

Le gain vient du **regroupement global** :

```text
toutes les signatures des 4 000 pools
→ groupées par slot
→ un getBlock par slot
→ décodage de toutes les transactions cibles du bloc, toutes pools confondues
```

Un bloc contenant 20 transactions de 10 pools différentes n'est fetché qu'une
fois. C'est ce qui rend le full run réaliste.

## Prochaines étapes

1. Traiter l’heure LIBRA complète (~33 000 signatures) et comparer les 5 min
   avec l’API Meteora.
2. Traiter 1 jour complet LIBRA.
3. Mesurer 10 pools sur 1 jour.
4. Estimer le volume de blocs pour les 4 000 pools.
5. Passer au regroupement global.
6. Écrire les Parquet finaux dans `/data/meteora/final`.
