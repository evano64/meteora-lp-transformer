# Selecteur / execution — essais du 2026-12-01

## 1. Fine-tune du selecteur avec cout realiste

Le selecteur de production `selector_ensemble_5m.pt` est un ensemble 5-fold
entraine sur 26 255 pool-jours. On l'a fine-tune avec un label
`clip(net - cost * repositions, -0.5, +2.0)` sur les memes donnees, puis evalue
top-5, TP2/SL-0.5, 118 jours.

| Modele | Cout eval | Moyenne/jour | Mediane | 1-2 % | DD |
|---|---:|---:|---:|---:|---:|
| Production | 0,01 % | +1,165 % | +1,240 % | 66,1 % | 0,31 % |
| Production | 0,05 % | **+0,942 %** | **+1,057 %** | **50,8 %** | **0,50 %** |
| Production | 0,10 % | **+0,780 %** | **+0,813 %** | **42,4 %** | **0,58 %** |
| Fine-tune c05 | 0,05 % | +0,907 % | +1,004 % | 50,8 % | 0,50 % |
| Fine-tune c10 | 0,05 % | +0,922 % | +1,047 % | 50,8 % | 0,50 % |
| Fine-tune c05 | 0,10 % | +0,728 % | +0,765 % | 40,7 % | 0,64 % |
| Fine-tune c10 | 0,10 % | +0,749 % | +0,754 % | 40,7 % | 0,63 % |

Conclusion : le cout-label seul **n'ameliore pas** le selecteur. La production
reste la reference.

## 2. Ranking loss + features cross-sectionnelles

Un MLP 5-fold a ete entraine from scratch avec :
- rangs cross-sectionnels par jour (fee yield, volume, turnover, vol, return) ;
- agregats de marche par jour ;
- listwise ranking loss par jour + MSE/BCE.

| Modele | Cout | Moyenne/jour | Mediane | 1-2 % | DD | Multiple |
|---|---:|---:|---:|---:|---:|---:|
| Production | 0,05 % | **+0,942 %** | **+1,057 %** | **50,8 %** | **0,50 %** | **3,02x** |
| MLP rank v2 | 0,05 % | +0,785 % | +0,787 % | 42,4 % | 0,66 % | 2,51x |
| Production | 0,10 % | **+0,780 %** | **+0,813 %** | **42,4 %** | **0,58 %** | **2,49x** |
| MLP rank v2 | 0,10 % | +0,656 % | +0,586 % | 34,7 % | 0,98 % | 2,16x |

Le ranking from scratch **degrade** ; il perd la representation de production.

## 3. LightGBM

Meme features + rangs, regresseur + classifiers target/danger, 5 folds.

| Modele | Cout | Moyenne/jour | Mediane | 1-2 % | DD | Multiple |
|---|---:|---:|---:|---:|---:|---:|
| Production | 0,05 % | **+0,942 %** | **+1,057 %** | **50,8 %** | **0,50 %** | **3,02x** |
| LightGBM | 0,05 % | +0,854 % | +0,850 % | 44,9 % | 0,63 % | 2,72x |
| Production | 0,10 % | **+0,780 %** | **+0,813 %** | **42,4 %** | **0,58 %** | **2,49x** |
| LightGBM | 0,10 % | +0,679 % | +0,695 % | 39,0 % | 0,77 % | 2,21x |

LightGBM ne bat pas le MLP de production.

## 4. Features v2 + transfer fine-tune

Ajout de tendance 1h/4h/12h/24h/48h, EMA, RSI, drawdown, acceleration
volume/fees/swaps, flags pump/crash. La premiere couche de production est
etendue de 18 a 53 features, les 18 colonnes d'origine sont copiees, les
nouvelles commencent a zero, puis fine-tune a faible LR.

| Modele | Cout | Moyenne/jour | Mediane | 1-2 % | DD | Multiple |
|---|---:|---:|---:|---:|---:|---:|
| Production | 0,05 % | **+0,942 %** | **+1,057 %** | **50,8 %** | **0,50 %** | **3,02x** |
| Transfer v2 | 0,05 % | +0,870 % | +0,914 % | 46,6 % | 0,62 % | 2,77x |
| Production | 0,10 % | **+0,780 %** | **+0,813 %** | **42,4 %** | **0,58 %** | **2,49x** |
| Transfer v2 | 0,10 % | +0,694 % | +0,695 % | 39,8 % | 0,71 % | 2,25x |

Toujours en dessous de la production. Le classement de production est proche
de son plafond avec ces donnees/features.

## 5. Le vrai gain : construction de portefeuille

Meme selecteur, mais top-5, **TP2 / SL-0,3**, **gate score 0,4** (cash si le
top score < 0,4), **vol 1h <= 8 %**.

| Config | Cout | Jours actifs | Moyenne calendaire | Mediane | 1-2 % | DD | Multiple |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0,05 % | 118 | +0,942 % | +1,057 % | 50,8 % | 0,50 % | 3,016x |
| **Top-5 SL-0,3 gate 0,4 vol<=8** | 0,05 % | 112 | **+0,986 %** | **+1,140 %** | **58,9 %** | **0,32 %** | **3,175x** |
| Baseline | 0,10 % | 118 | +0,780 % | +0,813 % | 42,4 % | 0,58 % | 2,494x |
| **Top-5 SL-0,3 gate 0,4 vol<=8** | 0,10 % | 112 | **+0,841 %** | **+0,952 %** | **48,2 %** | **0,39 %** | **2,679x** |

Top-3 pour 250 $ : +1,026 %/jour calendaire a 0,05 %, mediane +1,029 %,
1-2 51,8 %, DD 0,30 %, multiple 3,327x.

Le gain est present sur les deux moities du test (first/second half), mais le
**SL-0,3 par sleeve** reste une hypothese a valider en paper/live : le cout de
sortie au stop n'est pas modelise.

## 6. Conclusion

- Le selecteur de production reste la reference ; les retrains sur les memes
  donnees ne l'ameliorent pas.
- Le gain vient de l'**utilisation du classement** (top-K, SL, gate, filtre vol).
- Le prochain vrai levier est de **relabeliser sur l'execution 1h/35 %** et
  d'ajouter les features taxe/launchpad, pas de changer la taille du modele.

## Code

- `scripts/finetune_selector_cost.py`
- `scripts/train_selector_rank.py`
- `scripts/train_selector_lgbm.py`
- `scripts/finetune_selector_v2_transfer.py`
- `scripts/build_selector_features_v2.py`
- `scripts/eval_selector_grid.py`
- `runs/` (artefacts locaux, non versionnes)
