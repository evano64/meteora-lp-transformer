# Selecteur cross-pool avec attention — prototype

Premier prototype d'un selecteur qui voit **toutes les pools du jour** via une
attention de set (3 couches, 4 tetes, d_model=96) au lieu d'un MLP pointwise.

## Entree

- 18 features par pool-jour (volume, fees, volatilite, drift, TVL, bin_step,
  momentum, etc.) ;
- z-scores cross-sectionnels et moyenne du jour (54 features au total) ;
- masque de padding pour les jours a nombre variable de pools.

## Entrainement

- 71 jours train (pools train), 13 jours validation, 36 jours test late
  (pools test jamais vus).
- Labels : net PPO horaire no-partial, clip(-0.5, 2).
- Loss : Huber + BCE target/danger + petite composante listwise softmax.
- Test avec execution 5 min auto-width, net de 1 bp/reposition.

## Resultats

| Portefeuille | Moyenne / jour | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| Cross-pool top-5 late | +0,409 % | +0,366 % | **11,1 %** | 69,4 % | 0,93 % |
| Cross-pool top-3 late | +0,493 % | +0,452 % | 16,7 % | 77,8 % | 0,77 % |
| Cross-pool top-5 all | +0,794 % | +0,799 % | 40,7 % | 82,2 % | 0,93 % |
| **MLP selecteur 5 min top-5 late** | **+0,933 %** | **+1,052 %** | **52,8 %** | **86,1 %** | **0,21 %** |

Le prototype **ne bat pas** le selecteur MLP actuel. Il sur-apprend les pools
train (validation top-5 ~+1,3 %) et ne transfere pas aux pools test
(+0,4 %). Causes probables :

- seulement 18 features resumees, pas de vrais candles/token history ;
- entraine sur labels horaires, teste sur execution 5 min ;
- attention sur ~45–60 pools mais peu de jours (71 train) ;
- loss listwise trop faible.

## Verdict

**Non adopte.** Le selecteur MLP reste en production. Pour faire mieux, il faut
un modele hierarchique :

1. encodeur temporel par pool sur les 288 bougies 5 min (ou le latent du
   transformer d'execution) ;
2. token de pool riche (fees, risque, TVL, volume, momentum, age, drawdown) ;
3. attention cross-pool sur toutes les pools du jour ;
4. tete de risque/sortie + loss listwise portefeuille avec cout et CVaR ;
5. entrainement sur labels 5 min (le train24 5 min est en cours).

Le prototype actuel sert de base de code, pas de modele de production. Le
selecteur MLP reentraine sur labels 5 min fait +0,933 %/jour late, 52,8 % dans
1-2 %, DD 0,21 % : l attention cross-pool doit encore faire mieux.
