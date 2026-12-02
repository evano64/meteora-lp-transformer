# Eval reelle raw — resultats non valides (2026-12-02)

> Le test per-pool valide est dans
> `reports/portfolio_real_per_pool_2026-12-02/`. Il confirme l'absence d'edge
> robuste : mediane 0 %, moyenne 4 Go -0.41 %.

## Entrainement termine

Run `portfolio_ppo_clean_1_5m` : **2000 / 2000** iterations, 1 536 060 parametres,
87 min. Meilleur checkpoint = **iteration 1950**.

| Metrique validation (128 panels held-out) | Valeur |
|---|---:|
| `val_equity` | **1.0602** |
| Rendement 24 h | **+6.02 %** |
| Drawdown max | 9.60 % |
| Panels positifs | 25.0 % |
| `val_score = ret - 0.5*DD` | **+1.2255** |
| Repos / switches | 2.59 / 2.10 |
| Fees | 0.1745 |

Le gate synthetique est passe : `val_equity > 1`, `val_score > 0`, mieux que
keep-only. Le checkpoint final (iteration 2000) est moins bon
(`val_equity 1.0448`, score -0.59) ; c'est bien `best.pt` (1950) qu'il faut
utiliser.

## Eval reelle : lancee puis arretee

`scripts/eval_portfolio.py --checkpoint best.pt` sur les 7 lots + 200 panels du
4 Go. Les 7 lots ont produit des chiffres **absurdes** :

| Lot | Portfolio ret % | Per-pool mean % | Per-pool median % | Positifs | Repos | Switches | Fees |
|---|---:|---:|---:|---:|---:|---:|---:|
| extreme | -73.53 | -35.22 | -29.30 | 10 % | 11.7 | 7.8 | 0.363 |
| normal | -31.54 | -20.12 | -22.90 | 10 % | 6.3 | 3.6 | 0.125 |
| stable | +8.29 | +0.11 | 0.00 | 10 % | 0.5 | 0.1 | 0.013 |
| mixed_1 | **+3416.18** | **+317.31** | -7.77 | 10 % | 14.7 | 8.7 | 17.57 |
| mixed_2 | -2.09 | -21.75 | -0.03 | 20 % | 9.6 | 5.8 | 0.190 |
| mixed_3 | +371.73 | +58.54 | 0.00 | 30 % | 8.0 | 5.8 | 0.967 |
| mixed_4 | +45.63 | +18.16 | -0.16 | 30 % | 8.5 | 4.7 | 0.745 |

Les +3416 % et +371 % ne sont **pas** des resultats de strategie : ce sont des
artefacts de simulation. L'eval a ete arretee avant les 200 panels du 4 Go.

## Pourquoi ce n'est pas valide

1. **Panels non alignes temporellement** : les 10 pools d'un lot sont pris au
   premier episode disponible de chaque pool. Leurs barres 0..287 ne
   correspondent pas au meme timestamp. Le resultat "portfolio" est donc faux.
   Seul le per-pool est interpretable, et il est deja domine par les outliers.
2. **Fees reelles extrêmes** : le dataset reel contient des pics de `fees_sol`
   que le simulateur transforme en rendement enorme. Avec un churn de 8-15
   switches, le capital compose et explose.
3. **Churn reel** : le modele fait 6-15 repositions/switches sur le reel, contre
   2.6 en validation synthetique. Le gate `fee > 5e-5` est trop permissif sur
   les fees reelles, qui sont plus elevees que le synthetique 10x.
4. **Medianes negatives** : mixed_1 a une moyenne +317 % mais une mediane -7.8 %.
   La moyenne est portee par 1-3 pools extremes. Ce n'est pas une strategie
   robuste.

## Decision

**Ne pas publier ces chiffres comme performance reelle.** Le run est un succes
de validation synthetique, pas une preuve de transfert.

## Protocole corrige avant de refaire l'eval

1. **Alignement temporel** : construire des panels 10 pools avec un timestamp
   commun (ou evaluer uniquement per-pool).
2. **Winsoriser les fees** : cap au p99.9 par pool, et cap du `fee_rate`
   (`val/(tvl+val)`) pour eviter les explosions.
3. **Limiter le turnover** : max 3-5 actions par episode en eval, ou penalite
   forte ; comparer au checkpoint BC et a l'heuristique.
4. **Rapporter mediane, worst-5, % positifs**, pas seulement la moyenne.
5. **Baselines reelles** : cash, keep-only, BC, heuristique, PPO — sur les memes
   panels.
6. Ensuite seulement : ablation **SL 5 %**.

Le reel reste **test uniquement** ; aucun entrainement dessus.
