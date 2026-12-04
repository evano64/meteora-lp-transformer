# Test reel K=5 timestamp-aligned — apres correction du lookahead fees

Date : 2026-12-04

## Correction critique : lookahead d'une barre

En verifiant le test, un bug a ete trouve dans l'environnement :

- le modele observe les fees de la barre `t` au close de `t` ;
- il ouvre au prix `close[t]` ;
- puis `_update()` lui creditait les fees de la barre `t-1` apres incrementation,
  soit la barre `t` deja observee.

Autrement dit, il voyait les fees puis les encaissait : **lookahead d'une
barre**. Cela gonflait fortement les rendements, surtout sur les pools a gros
fees.

Correction :

- `PortfolioEnv(..., fee_lag=0)` et `BatchedPortfolioEnv(..., fee_lag=0)`
  encaissent maintenant les fees de la **barre suivante** ;
- `fee_lag=1` permet de reproduire l'ancien comportement pour comparaison ;
- test de regression : `tests/test_portfolio_fee_lag.py` (2 tests).

Les anciens resultats K=5 (`+38,99 %`, `+46,67 %`, `+18,05 %`) sont donc
**invalides** et remplaces par les chiffres ci-dessous.

## Protocole

- Checkpoints :
  - `runs/portfolio_800k_5m_500gb_epoch/best.pt`, iteration 2800 ;
  - `runs/portfolio_800k_5m_500gb_epoch/latest.pt`, iteration 2896.
- 5 pools par panel, 288 barres de 5 min, warmup 48, 240 decisions.
- Alignement : meme timestamp exact de premiere barre, pas seulement le meme
  epoch. Les pools d'un epoch peuvent demarrer a des heures differentes.
- Aucun TP/SL. `fee_scale=1.0`. Aucun entrainement sur le reel.
- `NET_t5` = moyenne trimmee 5-95 % des retours par panel.

## Resultats corriges — held-out

| Checkpoint | Source | Panels | Mean % | Median % | NET_t5 % | Worst5 % | Positifs | DD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| best 2800 | reserved70 | 24 | +31,28 | +12,40 | **+26,28** | -10,46 | 75,0 % | 5,7 % |
| best 2800 | eval300 | 182 | +84,99 | +15,97 | **+42,33** | -14,38 | 75,3 % | 7,3 % |
| latest 2896 | reserved70 | 24 | +61,14 | +17,01 | **+46,97** | -13,68 | 75,0 % | 5,1 % |
| latest 2896 | eval300 | 182 | +105,09 | +26,00 | **+51,31** | -2,37 | 74,2 % | 5,2 % |

Le latest 2896 est meilleur que le best 2800 sur le reel K=5, alors que le best
2800 avait ete selectionne sur le `NET_t5` synthetique.

## Test large all-real — best 2800

Pour verifier hors des 24 fenetres strictes :

- **6 297 panels**, **1 781 fenetres**, **31 485 episodes** ;
- 3 121 pools reels, 2 466 pools utilises ;
- 58 % des episodes du 4 Go ;
- pas un held-out strict : inclut les pools reserves pour un futur split reel.

| Agregation | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|
| Par panel (6 297) | +37,31 | +1,54 | **+15,20** | 61,0 % | 6,0 % |
| Par fenetre (1 781) | +14,64 | +0,60 | **+6,69** | 58,0 % | — |

Le panel-level surpondere les fenetres qui contiennent beaucoup de panels.
Le **window-level +6,69 %** est la lecture conservatrice. Le median par panel
n'est que **+1,54 %** : l'edge est reel mais tres inegal.

Par mois (panel-level) :

| Mois | Panels | Mean % | Median % | NET_t5 % | Positifs |
|---|---:|---:|---:|---:|---:|
| 2024-11 | 806 | +33,33 | +2,23 | +15,70 | 63,6 % |
| 2024-12 | 1 123 | +31,59 | +2,92 | +17,75 | 65,4 % |
| 2025-01 | 2 198 | +62,03 | +3,36 | +22,48 | 63,1 % |
| 2025-02 | 1 429 | +14,64 | +0,56 | +8,58 | 56,3 % |
| 2025-03 | 741 | +20,68 | +0,30 | +5,76 | 54,4 % |

Tous les mois sont positifs, mais l'edge decroit apres janvier 2025.

## Effet du format K=5 vs K=1 — best 2800

Sur les memes fenetres et les memes pools, en K=1 :

| Source | K | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|---:|
| reserved70_random | 1 | +10,40 | +0,26 | +6,90 | 53,3 % | 5,5 % |
| eval300_random | 1 | +16,26 | +0,00 | +4,38 | 38,2 % | 6,5 % |

Le selecteur K=5 ajoute donc encore **+19 points** (strict) et **+38 points**
(eval300) par rapport au K=1 sur les memes fenetres.

## Baselines — best 2800

Toutes les baselines ouvrent au warmup, centre 35 %, puis hold.

| Source | Policy | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---|---:|---:|---:|---:|---:|
| reserved70_random | first | -0,38 | +0,25 | -1,59 | 54,2 % | 12,3 % |
| reserved70_random | volume | +23,38 | +1,12 | +10,81 | 58,3 % | 10,9 % |
| reserved70_random | fee | -10,00 | -0,61 | -5,77 | 45,8 % | 19,1 % |
| reserved70_random | fee_tvl | +20,61 | +1,12 | +10,92 | 58,3 % | 14,0 % |
| eval300_random | first | -1,78 | -0,51 | -4,35 | 42,9 % | 15,9 % |
| eval300_random | volume | +4,46 | +1,71 | +2,44 | 62,1 % | 16,5 % |
| eval300_random | fee | -8,10 | -0,23 | -8,98 | 48,4 % | 24,3 % |
| eval300_random | fee_tvl | -0,84 | +0,98 | -2,42 | 54,9 % | 21,9 % |

Le modele bat les baselines, mais la baseline volume reste a +10,81 % sur le
strict : une partie de l'edge vient du choix de pools actifs, pas seulement du
timing.

## Lecture

1. **Le K=5 aligne reste positif apres correction** : +26,28 % strict et
   +42,33 % eval300 pour le best 2800 ; +46,97 % / +51,31 % pour le latest.
2. **Le test large confirme un edge plus modest** : +15,20 % panel-level et
   **+6,69 % window-level** sur 6 297 panels. Ce n'est plus seulement les 24
   fenetres strictes, mais ce n'est pas +40 %.
3. **Le latest 2896 bat le best 2800** sur le reel. La selection sur le
   synthetique n'est pas alignee avec le reel ; il faudra une validation
   reelle K=5 pour choisir le checkpoint.
4. **Le modele actuel a appris avec le lookahead**. Meme corrige a l'evaluation,
   il reste biaise : il a ete optimise pour encaisser les fees de la barre
   courante. Il faut **retrainer from scratch** avec l'environnement corrige.
5. **Les rendements absolus restent eleves** (+15 % a +42 % de NET_t5 sur 24 h)
   et les queues sont enormes (max > 1 000 % sur certains panels). Le plancher
   TVL et le compounding des fees dans l'environnement amplifient les pools a
   tres haut rendement. Le median +1,54 % et le window-level +6,69 % sont les
   chiffres les plus fiables.

## Limites

- 24 panels stricts seulement ; 25 pools utilises sur 70.
- Le test large all-real n'est pas un held-out strict et surpondere les
  fenetres avec beaucoup de panels.
- Les queues de fees/TVL reelles et le compounding intraday restent des
  sources d'optimisme.
- Pas de slippage/taxe d'execution supplementaire au-dela de l'environnement.
- Aucun TP/SL, conformement a la phase 1.

## Prochaine etape

1. **Retrainer le PPO 825k from scratch sur `synthetic_v3_500gb` avec
   `fee_lag=0`.** Le modele actuel a appris le lookahead.
2. Rejouer le test K=5 aligne (strict + eval300 + all-real).
3. Selectionner le checkpoint sur un melange val synthetique + K=5 reel.
4. Comparer per-pool large, K=5 aligned et live paper.
5. Ne scaler 10M/50M/100M qu'apres un `NET_t5` reel positif et stable sur
   plusieurs jeux de fenetres.

## Commandes

```bash
# Held-out + K=1 + baselines, environnement corrige
/home/legrandmonarqque/mg2/bin/python scripts/eval_real_k5_aligned.py \
  --checkpoint runs/portfolio_800k_5m_500gb_epoch/best.pt \
  --out runs/portfolio_eval_real_k5_aligned_fixed_full_best2800 \
  --compare-k1

# Test large all-real
/home/legrandmonarqque/mg2/bin/python scripts/eval_real_k5_aligned.py \
  --checkpoint runs/portfolio_800k_5m_500gb_epoch/best.pt \
  --out runs/portfolio_eval_real_k5_aligned_fixed_all_best2800 \
  --all-real --no-eval300 --no-top5 --no-baselines
```
