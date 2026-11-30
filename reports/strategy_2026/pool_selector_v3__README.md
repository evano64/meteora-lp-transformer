# Selecteur v3 — features multi-lags + candles + rangs

Objectif : battre le selecteur v2 5 min (+0,933 %/jour strict, 52,8 % dans
1-2 %, DD 0,21 %) avec des features plus riches.

## Features (63)

- 18 features v2 (volume, fees, volatilite, drift, TVL, bin_step, etc.) ;
- 2 lags historiques (retour, vol, range, volume, fees, drift) ;
- 14 features de bougies sur l'episode precedent : retours 1h/3h/6h/24h,
  volatilites 1h/6h/24h, acceleration volume/fees, range 6h, drawdown,
  position dans le range 24h, temps depuis high/low ;
- age, epoch, bin_step ;
- rangs cross-sectionnels du jour + medianes du jour (8 + 8).

## Resultats

### Pool-split (toutes les dates, 4/5 pools train)

| Portefeuille | Moyenne / jour | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| v3 top-3 | +1,220 % | +1,208 % | 65,3 % | 88,1 % | 0,50 % |
| v3 top-5 | +1,115 % | +1,243 % | 64,4 % | 87,3 % | 0,40 % |
| v2 5 min top-5 | +1,117 % | +1,214 % | 62,7 % | 87,3 % | 0,40 % |

### Time-split strict (70 % premiers jours -> 36 derniers, pools unseen)

| Portefeuille | Moyenne / jour | Mediane | 1-2 % | 0-3 % | DD |
|---|---:|---:|---:|---:|---:|
| v3 top-3 | +0,990 % | +0,656 % | 45,5 % | 81,8 % | 0,036 % |
| v3 top-5 | +0,777 % | +0,477 % | 36,4 % | 81,8 % | 0,026 % |
| v3 sans rangs top-5 | +0,654 % | +0,477 % | 36,4 % | 72,7 % | 0,126 % |
| **v2 5 min top-5** | **+0,933 %** | **+1,052 %** | **52,8 %** | **86,1 %** | **0,21 %** |

## Verdict

**Non adopte.** Le v3 pool-split est competitif same-day (top-3 meilleur en
moyenne, top-5 equivalent), mais en **strict time-split** il est nettement
moins bon que le v2 : +0,777 % vs +0,933 %, 36,4 % vs 52,8 % dans 1-2 %.
Les features multi-lags/candles/rangs sur-apprennent le profil train
(~222 pools/jour) et transferent mal au test (~40 pools/jour).

Le v2 reste le selecteur de production. Pour utiliser ces features il faudra :
- plus de jours/pools test pour stabiliser les rangs cross-sectionnels ;
- une regularisation plus forte / un encodeur par pool partage ;
- ou un modele hierarchique avec encodeur de bougies et attention cross-pool.
