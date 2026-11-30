# Selecteur hierarchique — 288 bougies + attention cross-pool

Objectif : voir toutes les bougies d'un pool et toutes les pools du jour, puis
sortir/rotationner.

## Architecture

- Encodeur par pool : CNN 1D sur les **288 bougies 5 min** (5 canaux : retour,
  range high-low, volume, fees, swaps) -> vecteur 96.
- Resume du pool : 63 features v3 (multi-lags, candles, rangs cross-sectionnels).
- Fusion resume + encodeur -> token 96.
- Attention cross-pool : 2 couches, 4 tetes, d_model 96, sur toutes les pools
  du jour (masque de padding).
- Tetes score / target / danger.

## Entrainement

- 71 jours train (pools train), 13 jours validation, 36 jours test late
  (pools test jamais vus).
- Labels 5 min auto-width, nets de 1 bp/reposition, clip(-0.5, 2).
- Loss Huber + BCE + listwise softmax, dropout 0.15, weight decay 2e-3.

## Resultats late (strict out-of-time)

| Portefeuille | Moyenne / jour | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| Hier top-3 | +1,026 % | +1,167 % | 52,8 % | 86,1 % | 0,358 % |
| Hier top-5 | +0,883 % | +0,948 % | 47,2 % | 86,1 % | 0,420 % |
| Hier top-10 | +0,715 % | +0,751 % | 41,7 % | 86,1 % | 0,213 % |
| **MLP v2 5 min top-5** | **+0,933 %** | **+1,052 %** | **52,8 %** | **86,1 %** | **0,209 %** |
| MLP v2 5 min top-3 | +1,093 % | +1,113 % | 52,8 % | 86,1 % | 0,510 % |

Blend v2 + hier (z-scores par jour) :

| Poids hier | Late top-5 mean | 1-2 % | DD |
|---:|---:|---:|---:|
| 0,00 (v2) | +0,933 % | 52,8 % | 0,209 % |
| 0,25 | +0,942 % | 50,0 % | 0,209 % |
| 0,50 | +0,923 % | 47,2 % | 0,420 % |
| 1,00 (hier) | +0,883 % | 47,2 % | 0,420 % |

## Verdict

**Non adopte.** Le modele voit bien les 288 bougies et toutes les pools, mais
en strict out-of-time il ne bat pas le MLP v2 top-5 : +0,883 % vs +0,933 %,
47,2 % vs 52,8 % dans 1-2 %, DD 0,42 % vs 0,21 %. Le blend a 25 % ameliore
legerement la moyenne (+0,942 %) mais degrade la frequence 1-2 % (50,0 %).

Le modele sur-apprend encore : validation top-5 ~+1,45 %, test late ~+0,88 %.
Il faudrait plus de jours/pools, une regularisation plus forte, et
eventuellement un pretraining de l'encodeur de bougies.
