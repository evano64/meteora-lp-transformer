# Fenetre calme — l'edge frais disparait-il ?

Deux tests :

1. **Holdout strict** (36 jours, selecteur `selector_ensemble_5m_time.pt`) :
   on classe les jours par la **volatilite realisee moyenne des 5 pools
   selectionnes**, puis on coupe en terciles. Le classement est ex-post (le
   selecteur ne connait pas la volatilite du jour), mais il repond a la
   question : quand les pools choisis sont calmes, le systeme gagne-t-il
   encore ?
2. **Sur les 118 jours** (selecteur de production, periode vue) : meme
   exercice, et split par le **fee yield precedent** des pools selectionnes.

Le TP2/SL est applique par pool, net de 1 bp/reposition. Le wallet n'est
disponible que sur les 36 jours du holdout.

## Holdout strict — split par volatilite des pools selectionnes

| Tercile | n | Vol. moyenne | Net TP2/SL moyen | Mediane | 1-2 % | Positifs | Final (12 j) | Net brut moyen | Wallet moyen | Wallet <0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Calme** | 12 | 0,31 | **+0,68 %** | +0,46 % | 41,7 % | 66,7 % | **1,085x** | +1,68 % | +2,21 % | 4/12 |
| Mid | 12 | 0,91 | +1,01 % | +1,08 % | 66,7 % | 91,7 % | 1,128x | +3,91 % | +5,93 % | 1/12 |
| Volatil | 12 | 1,72 | +1,23 % | +1,24 % | 75,0 % | 100 % | 1,158x | +27,49 % | +27,56 % | 0/12 |

## Holdout strict — split par fee yield precedent

| Tercile | n | Fee yield moyen | Net TP2/SL moyen | Mediane | 1-2 % | Positifs | Final (12 j) | Net brut moyen | Wallet moyen | Wallet <0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fee bas | 12 | 1,23 % | **+0,97 %** | +0,81 % | 50,0 % | 100 % | 1,123x | +12,40 % | +10,37 % | 0/12 |
| Fee mid | 12 | 2,87 % | +1,15 % | +1,25 % | 83,3 % | 91,7 % | 1,147x | +6,59 % | +10,62 % | 1/12 |
| Fee haut | 12 | 14,97 % | +0,81 % | +0,97 % | 50,0 % | 66,7 % | 1,102x | +14,08 % | +14,70 % | 4/12 |

Le fee yield le plus haut n'est **pas** le meilleur en TP2/SL : les pools qui
paient le plus sont aussi ceux qui ont le plus d'IL/crash. Le selecteur ML
sert justement a eviter ce piege ; un tri naif par fee yield fait 1 336 $
contre 1 418 $ pour le ML sur le holdout.

## 118 jours — split par volatilite de l'univers

| Regime | n | Vol. mediane | Net TP2/SL moyen | Mediane | 1-2 % | Positifs | Final | Net brut moyen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Calme | 39 | 0,22 | **+0,72 %** | +0,70 % | 46,2 % | 64,1 % | **1,323x** | +4,55 % |
| Mid | 40 | 0,66 | +1,29 % | +1,37 % | 67,5 % | 100 % | 1,672x | +12,83 % |
| Volatil | 39 | 1,18 | +1,28 % | +1,26 % | 79,5 % | 97,4 % | 1,643x | +15,04 % |

## 118 jours — split par volatilite des pools selectionnes

| Tercile | n | Vol. moyenne | Net TP2/SL moyen | Mediane | 1-2 % | Positifs | Final | Net brut moyen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Calme | 39 | 0,43 | **+0,63 %** | +0,52 % | 33,3 % | 66,7 % | **1,278x** | +1,97 % |
| Mid | 40 | 1,12 | +1,26 % | +1,22 % | 70,0 % | 97,5 % | 1,648x | +11,05 % |
| Volatil | 39 | 2,13 | +1,41 % | +1,50 % | 89,7 % | 97,4 % | 1,726x | +19,45 % |

## Lecture

- **L'edge ne disparait pas completement** dans le tercile calme : le
  TP2/SL fait **+0,63 a +0,72 %/jour** (1,28-1,32x sur 39 jours), avec
  64-67 % de jours positifs. Mais la frequence 1-2 % tombe a **33-46 %**
  contre 75-90 % dans le tercile volatil, et le brut tombe a +2 a +5 %/jour
  contre +19 a +27 %.
- **Le selecteur protege du calm** : le pool calme individuel perd (cohorte
  basse vol : net -0,30 %, wallet -1,22 %, 21/25 negatifs), mais le
  portefeuille **tourne vers les rares pools actifs** et reste positif.
- **Le vrai plancher, c'est le jour mort** : les 4 jours a volatilite nulle
  (20134, 20153, 20165, 20175) font **~0 %** net. Si tout le marche est mort,
  le systeme ne cree pas de frais ; il fait ~0 moins les couts.
- **Le fee yield haut n'est pas une garantie** : le tercile fee haut fait
  +0,81 % en TP2/SL (strict) et a 4/12 wallets negatifs, a cause de l'IL.
  Le selecteur ML equilibre fee et risque ; c'est pour cela qu'il bat le tri
  par fee yield.

## Limites

- 12 jours par tercile dans le holdout strict : petit echantillon.
- Le regime est classe **ex-post** ; le selecteur ne connait pas la
  volatilite du jour. C'est une analyse de regime, pas une strategie
  predictive.
- La periode 2024-2025 reste globalement volatile ; une vraie fenetre calme
  de plusieurs semaines manque dans le dataset.
- Le wallet n'est disponible que sur les 36 jours du holdout.

## Conclusion

Oui, l'edge **baisse** quand les pools selectionnes sont calmes, mais il ne
s'effondre pas : **~+0,65 %/jour en TP2/SL**, 1,28x sur 39 jours, 2/3 de jours
positifs. Le systeme ne gagne plus grace a la volatilite, il gagne grace a la
**rotation vers les pools encore actifs**. Si le marche entier est mort, le
rendement tend vers **0** ; c'est la limite honnete.

Fichiers : script `/tmp/opencode/calm_selected.py`, donnees
`runs/final_test/final_test.json` et `runs/stress_test/behavior.json`.
