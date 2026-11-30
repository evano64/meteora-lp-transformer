# Ablation TP / SL — selecteur 5 min top-5

Meme selection, meme execution 5 min auto-width, net de 1 bp/reposition.
TP/SL applique **par pool** (chaque sleeve), puis moyenne des 5 pools.

## Validation strict late (36 derniers jours, time-split)

| Variante | Moyenne / jour | Mediane | 1-2 % | 0-3 % | Positifs | CVaR 5 % | DD | Pire jour | Meilleur jour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TP2 + SL−0,5** | **+0,933 %** | **+1,052 %** | **52,8 %** | **86,1 %** | **86,1 %** | **−0,11 %** | **0,21 %** | −0,197 % | +2,00 % |
| sans TP ni SL | +12,011 % | +2,928 % | 5,6 % | 30,6 % | 80,6 % | −1,24 % | 1,34 % | −1,325 % | +107,84 % |
| SL seul (−0,5) | +12,216 % | +2,928 % | 8,3 % | 36,1 % | 86,1 % | −0,11 % | 0,21 % | −0,197 % | +107,84 % |
| TP seul (+2) | +0,728 % | +1,017 % | 50,0 % | 75,0 % | 75,0 % | −1,25 % | 1,35 % | −1,343 % | +2,00 % |

## Same-day (118 jours, selecteur pool-split)

| Variante | Moyenne / jour | Mediane | 1-2 % | 0-3 % | Positifs | CVaR 5 % | DD | Pire jour | Meilleur jour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **TP2 + SL−0,5** | **+1,117 %** | **+1,214 %** | **62,7 %** | **87,3 %** | **87,3 %** | **−0,15 %** | **0,40 %** | −0,403 % | +2,00 % |
| sans TP ni SL | +71,899 % | +6,138 % | 6,8 % | 21,2 % | 84,7 % | −1,11 % | 2,89 % | −2,893 % | +5 426,59 % |
| SL seul (−0,5) | +72,073 % | +6,181 % | 9,3 % | 22,9 % | 87,3 % | −0,15 % | 0,40 % | −0,403 % | +5 427,79 % |
| TP seul (+2) | +0,943 % | +1,159 % | 55,9 % | 79,7 % | 79,7 % | −1,26 % | 2,89 % | −2,893 % | +2,00 % |

## Lecture

- **Sans TP ni SL**, la moyenne explose (+12 % strict, +72 % same-day) mais elle
  est portee par des outliers : meilleur jour +107,84 % strict, +5 426,59 %
  same-day. La mediane monte, mais la bande 1-2 % s'effondre (5,6–6,8 %) et le
  DD passe a 1,34–2,89 %.
- **Sans TP (SL garde)** : le SL protege le tail (CVaR −0,11 %, DD 0,21 %),
  mais les gros gagnants tirent la moyenne a +12,2 %. La frequence 1-2 % reste
  faible (8,3 %). C'est le meilleur moyen “brut”, pas la meilleure regularite.
- **Sans SL (TP garde)** : le TP plafonne les gains, mais les pertes ne sont
  plus bornees. La mediane/positifs baissent (75 % strict), le DD monte a 1,35 %
  et la moyenne tombe a +0,728 % strict.
- **TP2 + SL−0,5** est la seule variante qui maximise la bande **1-2 %**
  (52,8 % strict, 62,7 % same-day), la bande **0-3 %** (86–87 %) et minimise le
  **DD** (0,21–0,40 %). Elle sacrifie les outliers positifs.

Conclusion : le 0,9 %/jour est un rendement **risk-controlled**, pas le maximum
de moyenne. Retirer le TP augmente la moyenne par les outliers ; retirer le SL
degrade le tail et le DD. Les deux sont utiles pour la regularite 1-2 %.

## Capital 1 000 $ — top-5, SL seul vs TP2/SL

Univers : 5 319 pool-jours test (312 pools), net 1 bp, composition journaliere.

| Periode | Variante | Capital final | Multiple | Max DD | Moyenne/jour | Mediane/jour |
|---|---|---:|---:|---:|---:|---:|
| strict late 36 j | **SL seul** | **31 918,83 $** | **31,9x** | 0,2 % | +12,22 % | +2,93 % |
| strict late 36 j | TP2+SL | 1 396,16 $ | 1,4x | 0,2 % | +0,93 % | +1,05 % |
| same-day 118 j | **SL seul** | **11 910 858 159 172,68 $** | **11,9 milliards x** | 0,4 % | +72,07 % | +6,18 % |
| same-day 118 j | TP2+SL | 3 700,44 $ | 3,7x | 0,4 % | +1,12 % | +1,21 % |

Le same-day SL seul est **absurde** : il est porte par des outliers (meilleur
jour +5 426 %). Ce n'est pas un capital realisable.

### Sensibilite au plafond par pool

| Plafond par pool | Strict late final | Same-day final |
|---:|---:|---:|
| 2 % (TP2) | 1 396 $ | 3 700 $ |
| 10 % | 2 598 $ | 61 926 $ |
| 20 % | 3 485 $ | 311 461 $ |
| 50 % | 5 104 $ | 4 300 470 $ |
| 100 % | 7 709 $ | 56 741 907 $ |
| aucun | 31 919 $ | 11 910 858 159 173 $ |

Le SL protege bien la **perte par pool** (max -0,5 %), donc le DD est faible.
Mais sans TP, le capital final depend entierement de la queue droite. Un
plafond realiste (liquidite, taille de position, TVL) reduit massivement le
resultat. Le SL seul n'est pas "peu risque" au sens du rendement realisable :
il est expose aux outliers et a la liquidite.
