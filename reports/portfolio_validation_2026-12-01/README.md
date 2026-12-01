# Validation du policy multi-pool — 2026-12-01

> **Mise a jour 2026-12-02** : le rendement fees/TVL du synthetique v2 etait
> sous-calibre d'environ 10x par rapport au reel. Une calibration explicite
> `SYNTH_FEE_SCALE = 10.0` (synthetique uniquement) a ete ajoutee. Voir
> `reports/portfolio_fee_calibration_2026-12-02/`. Les chiffres ci-dessous sont
> ceux du synthetique **non calibre** et restent historiques.

## Metrique

En RL, `policy_loss` n'est **pas** l'equivalent de la loss d'un LM : il mesure
seulement l'ampleur de la mise a jour de la politique, pas la qualite de la
politique. La metrique de performance est l'**equite finale sur des panels
tenus a l'ecart** :

- politique **deterministe** ;
- 288 barres de 5 min (24 h) ;
- capital initial = **1.0** ;
- **aucun TP, aucun SL** ;
- moyenne sur N panels independants.

`val_ret_pct = 100 * (val_equity - 1)`. Le score de selection est
`val_score = val_ret_pct - 0.5 * val_dd_pct`. On regarde aussi le pourcentage de
panels positifs, le worst-5 %, le turnover et les fees.

Le repere obligatoire est **cash = 1.0**. Un modele a 0.95 perd 5 % par jour,
meme si sa `policy_loss` baisse.

## Protocole de ce test

- Dataset : `synthetic_v2_500gb`, 5 000 premiers panels charges pour ce test rapide.
- 64 panels **held-out** (split deterministe, jamais utilise pour les gradients).
- Chargement des panels, pas de reel dans l'entrainement.
- Checkpoints : BC et PPO 1507 du run `portfolio_ppo_1_5m`.

Ce test est un **diagnostic**, pas l'evaluation finale : la validation
d'entrainement utilise 128 panels tires sur le dataset complet, et l'eval reelle
reste les 7 lots + le dataset naturel de 4 Go, en test uniquement.

## Resultats

| Politique | Equite | Ret % | Median % | DD % | Positifs | Worst-5 % | Repos | Switches | Out | Fees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cash | 1.0000 | +0.00 | +0.00 | 0.0 | 100 % | +0.00 | 0.0 | 0.0 | 0.0 | 0.0000 |
| keep-only 35 % | 0.9221 | -7.79 | -2.60 | 15.5 | 37.5 % | -33.98 | 1.0 | 0.0 | 69.7 | 0.0020 |
| heuristique BC | 0.8173 | -18.27 | -8.50 | 25.3 | 21.9 % | -76.04 | 5.6 | 0.4 | 4.6 | 0.0204 |
| checkpoint BC | 0.8056 | -19.44 | -8.98 | 26.2 | 21.9 % | -76.20 | 6.1 | 0.0 | 5.1 | 0.0178 |
| checkpoint PPO 1507 | 0.9115 | -8.85 | -2.32 | 18.7 | 35.9 % | -52.37 | 1.0 | 0.0 | 85.0 | 0.0195 |

## Lecture

- **Aucune politique ne bat cash.** Le meilleur checkpoint (PPO 1507) perd
  **8.85 %** par 24 h en moyenne, avec un drawdown moyen de 18.7 %.
- Le checkpoint 1507 **ouvre une fois puis ne switche plus** et reste hors range
  environ 85 barres. Il ne sait pas se retirer.
- Le BC et l'heuristique **churnent** (5.6-6.1 repositions) et perdent encore
  plus a cause des couts.
- Le keep-only perd 7.8 %, ce qui montre que le probleme n'est pas seulement le
  turnover : l'IL/les mouvements de prix dominent les fees sur ces panels.
- Les fees gagnees sont faibles (0.002-0.02) comparees aux pertes de prix.

## Cause structurelle

1. **Ouverture forcee a t=0** : l'environnement force `open` au premier pas.
   Le modele ne peut donc jamais choisir de rester cash ; au mieux il ouvre puis
   retire, en payant deux fois les couts.
2. **Pas d'historique a t=0** : `ret5`, `ret1`, `vol1`, `vol4` sont nuls au
   premier pas. Le modele choisit sans information de volatilite.
3. **BC toujours ouvert** : l'heuristique ouvre des qu'il n'y a pas de position,
   sans filtrer dead/launchpad/taxe ni exiger un rendement de fees suffisant.
4. **Checkpoint 1507 corrompu par l'update** : les metriques de l'iteration 1507
   viennent du rollout avant l'update ; le `model.pt` sauvegarde apres l'update
   est la politique qui a produit le NaN. La reprise depuis ce checkpoint a
   churne des le premier pas (145 repositions / 24 h) et a ete arretee.

## Prochain protocole (recommande)

- **Warmup de 48 barres** : demarrer les decisions apres l'historique, pour que
  vol/ret soient disponibles.
- **Autoriser withdraw a t=0** : le modele doit pouvoir ne pas ouvrir.
- **BC selectif** : ouvrir seulement si fees attendues suffisantes et si le pool
  n'est ni dead/launchpad ni surtaxe ; sinon withdraw.
- **BC + PPO from scratch**, validation 128 panels toutes les 25 iterations,
  `best.pt` selectionne sur `val_score`.
- **Gate avant eval reelle** : `val_equity > 1.0`, `val_score > 0` et mieux que
  keep-only. Sinon on corrige le generateur ou l'environnement, pas le test.
- **Reel = test uniquement** : 7 lots + 4 Go, phase 1 sans TP/SL, phase 2 SL 5 %
  seulement apres.
