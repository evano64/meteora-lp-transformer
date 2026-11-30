# Classifieur de crash token — resultat

Objectif : detecter les pool-jours a risque de crash token et filtrer le
selecteur top-5.

## Labels

Crash = episode courant avec au moins un des criteres :

- retour episode < −30 % ;
- max drawdown intra-episode < −40 % ;
- pire bougie 5 min < −15 %.

Features : 63 features v3 (multi-lags, bougies, rangs) connues avant l'episode.

## Modele

MLP 63 -> 128 -> 64 -> 1, dropout 0.2, BCE pondere.
Train 16 425 pool-jours, validation 3 171, test late 1 459.
Taux de crash : 22,2 % train, 17,2 % val, **6,8 % test** (fort decalage).

## Detection

| Metrique | Valeur |
|---|---:|
| AUC validation | 0,899 |
| AUC test late | **0,887** |
| Precision @0,5 | 0,272 |
| Recall @0,5 | 0,808 |
| Pools flagges @0,5 | 20,2 % |

Le classifieur **detecte** bien les crashes, mais avec beaucoup de faux positifs
car les crashes sont rares dans le test (6,8 %).

## Filtre du selecteur top-5 late

| Filtre | Moyenne | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| aucun | **+0,933 %** | **+1,052 %** | **52,8 %** | 86,1 % | 0,209 % |
| crash p<=0,6 | +0,787 % | +0,898 % | 38,9 % | 86,1 % | **0,026 %** |
| crash p<=0,7 | +0,801 % | +0,898 % | 38,9 % | 86,1 % | **0,026 %** |
| penalite score −0,2*p | +0,943 % | +0,995 % | 50,0 % | 86,1 % | 0,209 % |
| penalite score −0,5*p | +0,919 % | +0,960 % | 44,4 % | 86,1 % | 0,209 % |

Le filtre dur a p<=0,6 divise le DD par 8 (0,209 -> 0,026) mais fait chuter la
moyenne (0,933 -> 0,787) et la frequence 1-2 % (52,8 -> 38,9). La penalite
douce ne change presque rien.

## Verdict

**Non adopte pour le net.** Le classifieur est bon en detection mais le top-5
contient deja peu de crashes ; filtrer retire aussi des bons pools. Une version
**risk-averse** (p<=0,6) peut etre proposee si l'objectif est de minimiser le DD,
au prix de ~0,15 %/jour de moyenne et ~14 points de frequence 1-2 %.

Pour proteger le **wallet**, il faut un hedge/short ou une sortie intraday
entrainee, pas un filtre pool-jour.
