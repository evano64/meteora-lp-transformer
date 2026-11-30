# Allocation du capital entre pools

Le selecteur v2 choisit le **top-5** mais, jusqu'ici, repartissait le capital
en **equal-weight** (20 % par pool). Test de plusieurs schemes de ponderation,
a selection identique : seuls les poids changent.

Protocole : holdout strict 36 jours, selecteur `selector_ensemble_5m_time.pt`,
top-5, net 1 bp/reposition, TP2/SL par pool. Le poids s'applique au sleeve de
capital de chaque pool.

## Resultats — holdout strict 36 jours

| Scheme | Net moyen/jour | 1-2 % | Final net | Wallet brut moyen | Pire wallet | DD wallet | Max weight | Eff. N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-weight** | +0,977 % | 61,1 % | 1 418,21 $ | +10,85 % | **−7,68 %** | 9,18 % | 0,23 | 4,75 |
| Inverse vol | +1,117 % | 63,9 % | 1 490,60 $ | +4,54 % | −1,61 % | 1,61 % | 0,49 | 3,05 |
| Score / vol | +1,158 % | 63,9 % | 1 512,40 $ | +4,57 % | −1,44 % | 1,44 % | 0,51 | 2,89 |
| Kelly (score / vol²) | +1,198 % | 61,1 % | 1 534,00 $ | +3,02 % | −1,64 % | 1,64 % | 0,61 | 2,24 |
| **Score / vol, floor 5 %, cap 50 %** | **+1,133 %** | **66,7 %** | **1 498,90 $** | **+5,15 %** | **−1,61 %** | **1,61 %** | **0,42** | **3,34** |
| Kelly, floor 5 %, cap 50 % | +1,122 % | 55,6 % | 1 493,10 $ | +5,19 % | −2,12 % | 2,12 % | 0,46 | 3,05 |

Le **score / vol avec floor 5 % et cap 50 %** est le meilleur compromis :
il ameliore le net de **+0,156 %/jour** (1 418 -> 1 499 $), fait passer les
jours 1-2 % de 61,1 a 66,7 %, et **divise le pire wallet par 4,8**
(−7,68 % -> −1,61 %). Le max weight reste 42 %, l'effective N 3,34.

Le Kelly pur est legerement meilleur en net (+1,198 %) mais concentre
davantage (max 61 %, eff. N 2,24) et ne fait pas mieux en tail. Le score/vol
est plus robuste.

## Robustesse

| Periode | Equal net | Score/vol cap 50 % | Final equal | Final score/vol |
|---|---:|---:|---:|---:|
| Production, 118 jours | +1,102 % | **+1,165 %** | 3 634 $ | **3 911 $** |
| Production, 36 derniers jours | +0,979 % | **+1,147 %** | 1 419 $ | **1 506 $** |
| Strict, 18 premiers jours | +1,176 % | **+1,274 %** | 1 234 $ | 1 256 $ |
| Strict, 18 derniers jours | +0,778 % | **+0,991 %** | 1 149 $ | 1 194 $ |

Le gain est present dans **toutes** les sous-periodes, pas seulement sur les
36 jours. C'est un vrai levier d'allocation, pas un fit d'un jour.

## Interpretation

- Le equal-weight sur-pondere les pools **hautes vol** qui portent les
  outliers mais aussi l'IL et les crashes. Le score/vol sur-pondere les pools
  **haut score / basse vol**, plus reguliers.
- Le wallet brut equal-weight fait 24 980 $ parce qu'il capture les gros
  outliers ; le score/vol fait 5 695 $. Mais le **net TP2/SL** est meilleur
  (1 499 $ contre 1 418 $), et le pire wallet est **−1,61 % contre −7,68 %**.
- Le Kelly/vol² est plus agressif : +1,198 % net, mais max weight 61 % et
  eff. N 2,24. A eviter sans cap.
- Le cap 50 % + floor 5 % est important : il evite qu'un seul pool prenne
  60-70 % du capital et maintient 5 sleeves.

## Recommendation

**Deploye sur la page 8085** (`portfolio.html` / `index.html`) depuis le
2026-11-30. L'equal-weight reste disponible dans `portfolio_equal.html` et
`portfolio_days_equal.json`. Resultat page 118 jours : moyenne +1,165 %/jour,
mediane +1,240 %, 1-2 % 66,1 %, multiple 3,911x, DD 0,311 %. L'equal :
+1,102 %/jour, 64,4 %, 3,634x, DD 0,403 %.

Le detail :

- net +1,133 %/jour sur le holdout strict, 1,499x ;
- 66,7 % de jours dans 1-2 % ;
- pire wallet −1,61 %, sous la tolerance −2 % ;
- max weight 42 %, 3,3 pools effectifs.

Le poids est calcule a partir du score du selecteur et de la volatilite de
l'episode precedent ; les deux sont disponibles a la frontiere de journee.
Chaque pool recoit son sleeve, et l'executeur 5 min tourne avec ce capital.

Ce n'est **pas** encore du switching intraday : la rotation reste journaliere.
Pour switcher en intraday, il faut un routeur 1h/5m (voir
`runs/selector_status/README.md`).

Fichiers : scripts `/tmp/opencode/allocation_constrained.py` et
`/tmp/opencode/allocation_final_check.py`.
