# Largeur de range — ablation à 50 $

Question : le modele choisit-il la taille de son range, et un range plus serre
gagne-t-il plus ?

## Ce que fait le modele actuel

Le modele 5 min a bien une **tete width** (0,5 %, 1 %, 2 %, 5 %, 10 %, 20 %,
35 %), mais en production la largeur est **imposee** par l'auto-width :

```
target = clip(4 * vol_fast, 0,5 %, 35 %)
puis la largeur discrete la plus proche (0,5 / 1 / 2 / 5 / 10 / 20 %)
```

La tete width est ignoree a l'execution. Pire : dans l'entrainement
`--auto-width`, la largeur est remplacee **apres** le calcul du log-prob ;
la tete width n'est donc pas alignee avec l'action executee. Le modele
apprend surtout **quand ouvrir / retirer / quel side**, pas **quelle largeur**.

## Ablation — top-1 strict, 36 jours, wallet 50 $

Capital 0,6 SOL + 0,108 SOL gas = ~0,708 SOL (~50 $), 5 min, TP2/SL par pool.

| Largeur | Net moyen/jour | Mediane | Repos./jour | Final TP2/SL | Pire jour | Wallet TP2/SL |
|---:|---:|---:|---:|---:|---:|---:|
| Auto-width | +11,018 % | +1,740 % | 38,2 | 1 508,9 $ | −7,08 % | 1 461,7 $ |
| 0,5 % | +10,796 % | +1,229 % | **103,2** | 1 361,4 $ | −7,18 % | 1 383,1 $ |
| 1 % | +7,537 % | +1,613 % | 92,6 | 1 369,2 $ | −7,18 % | 1 329,2 $ |
| 2 % | +2,698 % | +0,784 % | 71,4 | 1 309,1 $ | −7,23 % | 1 361,4 $ |
| 5 % | +11,163 % | +0,792 % | 48,2 | 1 346,1 $ | −8,88 % | 1 475,6 $ |
| 10 % | +37,748 % | +2,114 % | 35,1 | 1 478,2 $ | −6,48 % | 1 498,4 $ |
| **20 %** | +11,371 % | +1,840 % | 27,3 | **1 531,1 $** | −5,17 % | 1 479,5 $ |
| **35 %** | +30,095 % | +1,881 % | **17,2** | 1 526,9 $ | **−4,95 %** | 1 444,6 $ |

## Lecture

- **Range plus serre ≠ plus de net** : le 2 % est le pire (1 309 $), le 0,5 %
  fait 103 repositions/jour et 1 361 $. Le fee share augmente quand le range
  est serre, mais l'out-of-range, l'IL et les repositions annulent le gain.
- **Les ranges larges 20-35 % sont les meilleurs à 50 $** : 1 527-1 531 $,
  moins de repositions (17-27/jour), pire jour −4,95 à −5,17 %.
- Le **35 %** est le meilleur compromis live : 17,2 repositions/jour (vs 38,2
  pour l'auto-width), pire jour −4,95 % (vs −7,08 %), final 1 527 $ (vs
  1 509 $). Le 20 % a un final très légèrement supérieur (1 531 $) mais 27
  repositions.
- L'auto-width n'est donc **pas optimal à 50 $** : il est trop serre (2-10 %)
  et repositionne trop. Pour le live-lite, forcer **20-35 %** est plus
  rentable en net de coûts.

## Conclusion

- Le simulateur **modelise bien la concentration** : un range serre donne plus
  de frais par capital **tant qu'il reste in-range**, mais le net n'est pas
  monotone.
- Le modele actuel **ne choisit pas** la largeur : l'auto-width l'impose. La
  tete width n'est pas alignée avec l'action executee dans l'entrainement.
- Pour le live 50 $, utiliser un **range large fixe 20-35 %** est plus
  robuste que l'auto-width. Le 35 % a le moins de repositions et le meilleur
  pire jour.
- Si on veut une vraie politique de largeur : ajouter un **width residual**
  autour d'une base large (le modele choisit ±1/±2 crans), avec le log-prob
  correct. C'est le prochain test propre.

## Limites

- Fee model synthétique (bins incomplets) ; le classement des largeurs reste
  indicatif.
- Top-1, 36 jours, un seul regime.
- Le 35 % est masque dans le modele (`width_mask=7`) ; l'ablation le force a
  l'execution, ce qui est permis par l'env.

Fichiers : `/tmp/opencode/width_ablation_50.py`.
