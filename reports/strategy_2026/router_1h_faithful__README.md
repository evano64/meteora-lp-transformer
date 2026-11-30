# Reallocation 1 h fidele — flat au debut de chaque heure

Le prototype precedent utilisait le net horaire du **rollout quotidien**
(proxy). Ici, on ferme la position a la frontiere de l'heure et on **rouvre
from flat** dans le pool choisi, avec 12 pas du modele 5 min.

## Protocole

- 36 jours late, top-20 du **selecteur strict**, routeur 1 h strict.
- Pour chaque heure h et chaque pool selectionne : env neuf, `keep` pendant
  `h*12` pas (flat, contexte), puis **12 pas** du modele 5 min.
- 4 104 episodes frais (36 x 24 x ~5), 10 SOL / 0,5 SOL gas, memes frais
  observes, `max_bins=70`.
- TP/SL **par trade horaire** `[-0,5 %, +2 %]`, puis cap journalier
  `[-0,5 %, +2 %]`, switch 5 bp par sleeve changee.
- Poids score/vol (floor 5 %, cap 50 %) ou equal.

## Resultats — 36 jours late

| Strategie | Moyenne/jour | Mediane | 1-2 % | 0-3 % | Multiple | DD | CVaR 5 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Daily strict score/vol | +1,179 % | +1,238 % | 69,4 % | 86,1 % | 1,524x | 0,085 % | -0,044 % |
| **1h fidele score/vol, TP trade + cap jour** | **+1,617 %** | **+2,000 %** | **80,6 %** | **86,1 %** | **1,779x** | **0,130 %** | -0,080 % |
| 1h fidele equal, TP trade + cap jour | +1,601 % | +2,000 % | 80,6 % | 86,1 % | 1,770x | 0,330 % | -0,180 % |
| 1h fidele score/vol, **sans cap jour** | +7,852 % | +6,857 % | 0,0 % | 13,9 % | 14,198x | 0,130 % | -0,080 % |
| Wallet 1h score/vol (h=0 approx net) | +1,670 % | +2,000 % | 83,3 % | 86,1 % | 1,814x | 0,090 % | -0,080 % |

Le **TP par trade** est important : sans lui, les heures a +453 % (outlier de
fee model) dominent. Avec le TP/SL horaire et le cap journalier, la strategie
fait **+1,617 %/jour, 1,779x, 80,6 % de jours 1-2 %, DD 0,130 %**.

Mais le **raw sans cap journalier est +7,852 %/jour** (14,2x) : le +1,6 % est
le **cap** qui coupe une strategie beaucoup plus volatile. Ce n'est pas une
promesse de 1,6 %/jour ; c'est la version risque-limitee d'un edge brut tres
outlier-driven.

## Haircut de frais

On scale les nets horaires positifs par `alpha` (les pertes restent) :

| alpha frais | Moyenne/jour | 1-2 % | Multiple | DD |
|---:|---:|---:|---:|---:|
| 100 % | +1,617 % | 80,6 % | 1,779x | 0,130 % |
| 75 % | +1,590 % | 80,6 % | 1,763x | 0,270 % |
| **50 %** | **+1,505 %** | **77,8 %** | **1,710x** | **0,400 %** |
| **30 %** | **+1,330 %** | **69,4 %** | **1,607x** | **0,520 %** |
| 0 % | -0,423 % | 0,0 % | 0,858x | 14,17 % |

Le routeur **survit a une division par 2 des frais** (+1,505 %, 1,710x) et
encore a 30 % (+1,330 %, 1,607x). C'est mieux que le daily, qui tombe a
+0,918 % a 50 %. Mais a 0 % de frais, il perd -0,42 %/jour : le tail est
fee-dependent.

## Ce que ca prouve

- Le signal horaire n'est **pas** un artefact du proxy : la reallocation
  fraiche fait mieux que le proxy (+1,617 % vs +1,461 %) et que le daily
  (+1,179 %).
- Il survit a un **haircut de frais de 50 %** et au cout de switch 5 bp.
- Le TP/SL par trade est necessaire ; sans lui, les outliers de fee model
  explosent.

## Ce que ca ne prouve pas

- Le **raw +7,85 %/jour** est trop beau pour etre vrai : il vient du fee model
  et des outliers horaires. Le +1,6 % est le cap, pas le rendement brut.
- Le TP/SL par **trade horaire** est un nouveau cadre de risque, different du
  TP/SL **par pool-jour** du daily. La comparaison directe +1,617 vs +1,179
  n'est pas parfaitement apples-to-apples.
- Le wallet h=0 est approxime par le net (bug `eq0=0` sur le premier pas) ;
  l'effet est faible mais a corriger.
- 36 jours, un seul regime (fevrier-mars 2025), modele entraine sur 2024-2025.
- Les frais 2026 des pools liquides (cbBTC, MET, HYPE, JUP...) sont plus bas
  que les memecoins 2024-2025 ; il faut le retrain 2026.

## Verdict

**Meilleur candidat a ce jour, mais pas encore deployable.** La reallocation
1 h fidele confirme le signal, bat le daily et survit a un haircut de frais de
50 %. Le rendement affiche est **cap-dependent** et outlier-driven ; il faut
le retrain 2026 et une mesure de frais reels avant de le prendre au serieux.

## Fichiers

- `runs/router_1h_faithful/results.json` : resultats.
- `runs/router_1h_faithful/hourly.pkl` : 4 104 heures fraiches.
- `/tmp/opencode/faithful_realloc.py` : rollout + simulation.
- `/tmp/opencode/faithful_haircut.py` : haircut de frais.
