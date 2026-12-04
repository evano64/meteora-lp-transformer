# Test réel final — best 2800 (2026-12-04)

## Protocole

- Checkpoint : `runs/portfolio_800k_5m_500gb_epoch/best.pt`, **itération 2800**.
- **7 lots** : tous les épisodes des 70 pools (1 226 épisodes).
- **4 Go** : 500 pools held-out, hors 70 pools réservés, un épisode par pool.
- Per-pool **K=1**, 24 h, **sans TP/SL**, frais réels, aucun entraînement sur le réel.
- Le résultat “portfolio 10 pools” n’est pas valide : les pools d’un lot ne sont pas alignés temporellement. Le per-pool est le test valide.

## Résultats

| Jeu | n | Mean % | Median % | **NET_t5 %** | Positifs | DD % | Worst5 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| extreme | 58 | −9,96 | −0,10 | **−7,34** | 17,2 | 13,0 | −68,5 |
| normal | 38 | −2,29 | −0,19 | **−1,96** | 7,9 | 5,2 | −26,6 |
| stable | 346 | +9,55 | +0,36 | **+5,28** | 54,9 | 3,5 | −6,5 |
| mixed_1 | 172 | +81,15 | −0,20 | **−1,88** | 22,1 | 5,2 | −17,5 |
| mixed_2 | 246 | +10,92 | −0,20 | **+0,96** | 38,2 | 7,0 | −17,2 |
| mixed_3 | 170 | +52,05 | +0,01 | **+39,43** | 50,6 | 3,7 | −11,9 |
| mixed_4 | 196 | +1,26 | −0,20 | **−1,77** | 25,0 | 6,4 | −20,3 |
| **4 Go** | **500** | **+3,08** | **−0,20** | **−0,59** | **16,0** | **4,8** | **−17,8** |
| **7 lots agrégé** | 1 226 | +23,15 | 0,00 | **+3,36** | 38,3 | — | — |
| **Tout** | 1 726 | +17,33 | −0,19 | **+1,64** | 31,9 | — | — |

## Lecture

- Sur le **4 Go**, le test représentatif : **NET_t5 −0,59 %**, médiane −0,20 %, **16 % d’épisodes positifs**, DD 4,8 %, worst-5 −17,8 %. **Niveau N0 — perdant.**
- La moyenne +3,08 % est portée par quelques outliers ; la métrique robuste est négative.
- Les **7 lots agrégés** donnent NET_t5 +3,36 %, mais c’est un ensemble **cherry-picked** : extreme et normal sont négatifs, stable/mixed_3 portent tout.
- Le best val synthétique **N4 (6,85 %)** ne transfère **pas** sur le 4 Go : **N0**.
- L’ancien modèle portfolio faisait −0,41 % de moyenne et 0 % de médiane sur le 4 Go. Le nouveau fait +3,08 % de moyenne mais **−0,59 % de NET_t5** et −0,20 % de médiane : le gain moyen est un artefact de queue, pas un edge robuste.

## Mise à jour — test K=5 aligné

Un second test a été ajouté le 2026-12-04 : `reports/real_k5_aligned_2026-12-04/README.md`.
Il évalue le même checkpoint dans le format d'entraînement, avec 5 pools réels
timestamp-alignés (même timestamp exact de départ, même grille 5 min).

**Correction importante** : l'environnement créditait les fees de la barre
déjà observée après l'entrée au close (lookahead d'une barre). Les premiers
chiffres K=5 (+38,99 % / +46,67 %) étaient gonflés. L'environnement est corrigé
depuis (`fee_lag=0`, test de régression), et les résultats valides sont :

- `reserved70_random` : 24 panels, **NET_t5 +26,28 %**, médiane +12,40 %, 75,0 % positifs.
- `eval300_random` : 182 panels, **NET_t5 +42,33 %**, médiane +15,97 %, 75,3 % positifs.
- `latest` 2896 : +46,97 % / +51,31 %.
- test large all-real : 6 297 panels, **+15,20 % panel-level**, **+6,69 % window-level**.
- K=1 sur les mêmes fenêtres : +6,90 % / +4,38 %.
- Baselines volume/fee/TVL : +10,92 % au mieux sur le strict, +2,44 % sur eval300.

Donc le per-pool K=1 reste N0, mais le format K=5 aligné reste positif après
correction. Les deux tests ne mesurent pas la même chose ; le K=5 est le format
d'entraînement, mais il ne couvre que 24 fenêtres strictes (biais de sélection).
Il ne suffit pas à valider le live à lui seul. Le modèle actuel a en plus été
entraîné avec le lookahead : il faut le retrainer sur v3 avec l'environnement
corrigé avant de conclure.

## Verdict

**Le test per-pool K=1 échoue.** Le modèle n'est pas déployable en l'état sur ce
format :

- pas d’edge médian sur le 4 Go ;
- NET_t5 négatif ;
- seulement 16 % d’épisodes positifs ;
- queue gauche −17,8 % (worst-5).

Il ne faut pas passer au live ni scale 10M sur cette base. Le prochain levier est le **réel dans l'entraînement** (split réel : 2 751 pools train, 70 test + 300 eval réservés), ou une correction du générateur v3. Le synthétique seul ne transfère pas.

Le test K=5 aligné est un signal positif complémentaire, mais il ne remplace
pas le test per-pool large : il faut les deux avant de conclure.

## Fichiers

- `runs/portfolio_eval_real_best2800/results.json` : tous les épisodes.
- `runs/portfolio_eval_real_best2800/README.md` : table brute.
- `runs/portfolio_800k_5m_500gb_epoch/test.json` : résumé injecté au dashboard.
- `scripts/eval_real_per_pool.py` : évaluation per-pool + NET_t5.
