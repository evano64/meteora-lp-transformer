# Routeur 1 h — prototype

Objectif : re-selectionner les pools **chaque heure** dans le top-20 quotidien,
au lieu de garder le top-5 toute la journee, et voir si le modele 5 min peut
switcher de pool en intraday.

## Protocole

- Univers : **top-20 quotidien** du selecteur de production
  (`selector_ensemble_5m.pt`), 118 jours, 2 057 episodes.
- Rollout pas-a-pas du modele 5 min (`model_best.pt`) sur chaque episode :
  288 pas, net/equity/prix par pas.
- Router : MLP 41 features -> 64 -> 64 -> 1, Huber, train sur les jours
  `< 2025-02-11`, validation sur 11 jours, test sur les **36 jours late**
  (`>= 2025-02-14`).
- Features : 18 features du selecteur (episode precedent) + stats 1 h/4 h/12 h
  (retour, vol, range, volume, fees, swaps) + heure + score quotidien + rang
  + temps dans la journee.
- Cible : **net de l'heure suivante** du rollout 5 min (pas de look-ahead :
  les features s'arretent a `h*12`).
- Simulation : top-5 par heure, poids equal ou score/vol (floor 5 %, cap 50 %),
  **cap journalier [-0,5 %, +2 %]**, cout de switch 0/2/5/10 bp par sleeve
  changee.

Attention : le net horaire est un **proxy forward** du rollout quotidien, pas
une reallocation fraiche (le modele avait parfois une position ouverte avant
l'heure). C'est un test de signal, pas encore une simulation fidelle.

## Resultats — 36 jours late

| Strategie | Moyenne/jour | Mediane | 1-2 % | 0-3 % | Multiple | DD | CVaR 5 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Daily production equal | +1,039 % | +1,250 % | 63,9 % | 86,1 % | 1,450x | 0,126 % | — |
| **Daily production score/vol** | **+1,188 %** | **+1,281 %** | **77,8 %** | **86,1 %** | **1,529x** | **0,085 %** | -0,043 % |
| 1h router equal, switch 5 bp | +1,378 % | +2,000 % | 69,4 % | 80,6 % | 1,634x | 0,500 % | -0,403 % |
| **1h router score/vol, switch 5 bp** | **+1,499 %** | **+2,000 %** | **75,0 %** | **86,1 %** | **1,706x** | **0,271 %** | -0,142 % |
| 1h router score/vol, switch 0 bp | +1,547 % | +2,000 % | 77,8 % | 86,1 % | 1,736x | 0,171 % | -0,092 % |
| 1h router score/vol, switch 10 bp | +1,439 % | +2,000 % | 75,0 % | 86,1 % | 1,671x | 0,371 % | -0,192 % |
| Top-5 **aleatoire** 1h, switch 5 bp (mediane) | +0,591 % | — | — | — | 1,234x | — | — |
| Top-5 **aleatoire** 1h, switch 0 bp (mediane) | +0,980 % | — | — | — | 1,418x | — | — |
| **Oracle** 1h (meilleur top-5 par heure) | +1,671 % | +2,000 % | 83,3 % | 86,1 % | 1,814x | 0,255 % | -0,130 % |

Lecture :

- Le routeur 1 h **bat le daily score/vol** : +1,499 %/jour et 1,706x contre
  +1,188 % et 1,529x. Il est proche de l'oracle (1,814x).
- Il **bat largement le top-5 aleatoire** 1 h : 1,706x contre 1,234x (mediane,
  5 bp). Le signal horaire n'est donc pas du bruit.
- Le cout de switch 5 bp coute ~0,05 %/jour ; a 10 bp, le routeur fait encore
  1,671x. L'edge survit au cout.
- Le routeur est **moins regulier** que le daily : 75,0 % de jours 1-2 %
  contre 77,8 %, et un DD de 0,271 % contre 0,085 %. Le CVaR est -0,142 %
  contre -0,043 %. Le gain de moyenne se paie en tail.

## Version stricte — selecteur strict

Pour verifier que le resultat ne vient pas du selecteur de production, meme
router avec le **top-20 du selecteur strict** (`selector_ensemble_5m_time.pt`)
et ses scores. Le test late reste le meme (36 jours).

| Strategie | Moyenne/jour | 1-2 % | Multiple | DD | CVaR 5 % |
|---|---:|---:|---:|---:|---:|
| Daily strict score/vol | +1,179 % | 69,4 % | 1,524x | 0,085 % | -0,044 % |
| **1h router strict score/vol, 5 bp** | **+1,461 %** | **75,0 %** | **1,683x** | **0,263 %** | -0,138 % |
| 1h router strict score/vol, 10 bp | +1,418 % | 75,0 % | 1,658x | 0,363 % | -0,274 % |
| Top-5 aleatoire 1h, 5 bp (mediane) | +0,591 % | — | 1,234x | — | — |
| Oracle 1h | +1,673 % | 83,3 % | 1,816x | 0,255 % | -0,130 % |

Le gain tient avec le selecteur strict : **+1,461 %/jour et 1,683x contre
+1,179 % et 1,524x** pour le daily strict. Le routeur reste au-dessus du
random (1,234x) et proche de l'oracle (1,816x). Le cout de switch 10 bp le
laisse a 1,658x. C'est donc un **signal horaire reel**, pas un artefact du
selecteur de production.

Attention : le daily strict de ce tableau est le **rollout** (net brut, sans
le cout 1 bp/reposition), donc plus haut que le +0,977 %/1,418x du test final
officiel. La comparaison relative reste valable.

## Ce qui est solide / ce qui ne l'est pas

**Solide :**

- Test temporel : router entraine avant le 2025-02-11, teste apres.
- Features causales : les stats 1 h/4 h/12 h s'arretent a l'heure de decision.
- Le routeur bat le random et l'equal-weight, et reste au-dessus du daily
  avec 10 bp de switch.
- Le cap journalier [-0,5, +2] est applique aux deux strategies 1 h.

**Pas encore solide :**

- Le net horaire vient du **rollout quotidien** : si le modele avait une
  position ouverte avant l'heure, le rendement de l'heure suivante inclut
  cette position. Une vraie reallocation fermerait et rouvrirait, donc le
  rendement serait different. C'est un **proxy de signal**, pas un backtest
  d'execution.
- Le top-20 vient du **selecteur de production**, qui a vu la periode via
  d'autres pools. Le test est out-of-time pour le routeur, mais pas totalement
  pour le score quotidien. Il faut refaire avec le **selecteur strict**
  (`selector_ensemble_5m_time.pt`) et son top-20.
- Le cap [-0,5, +2] est au niveau **portefeuille**, alors que le daily applique
  le TP/SL **par pool**. Les profils de risque ne sont pas identiques.
- 36 jours, un seul regime.

## Verdict

**Prototype prometteur, pas encore une preuve.** Le signal horaire existe :
le routeur fait **+1,50 %/jour, 1,706x, 75 % de jours 1-2 %** sur le test late,
contre **+1,19 %, 1,529x, 77,8 %** pour le daily score/vol, et **1,234x** pour
le random 1 h. Mais il faut :

1. ~~refaire avec le selecteur strict et son top-20~~ (fait : +1,461 %,
   1,683x, voir ci-dessus) ;
2. une **vraie reallocation** : `withdraw_total` a l'heure h, ré-ouverture
   dans le nouveau pool, couts et slippage inclus ;
3. un test sur un **deuxieme regime** (pas seulement fevrier-mars 2025).

Si ces trois tests tiennent, le routeur 1 h devient un candidat de production.
En l'etat, il ne faut pas le deployer : le proxy peut surestimer le rendement.

## Fichiers

- `runs/router_1h/results.json` : resultats, random cape, oracle.
- `runs/router_1h/router.pt` : modele du routeur.
- `/tmp/opencode/router_1h.py` : entrainement + simulation.
- `/tmp/opencode/router_rollouts.pkl` : rollouts pas-a-pas (2 057 episodes).
- `/tmp/opencode/router_candidates.json` : top-20 quotidien.
