# Test reel K=5 timestamp-aligned — best 2800

Date : 2026-12-04

## Ce qui a ete ajoute

- `scripts/eval_real_k5_aligned.py` : construit des panels de 5 pools reels
  avec **exactement le meme timestamp de depart** et la meme grille 5 min,
  puis evalue un checkpoint dans le format d'entrainement K=5.
- `runs/portfolio_eval_real_k5_aligned_best2800/` : resultats complets
  (`results.json`, `README.md`).
- `reports/real_k5_aligned_2026-12-04/summary.json` : resume sans les lignes
  par panel.

## Protocole

- Checkpoint : `runs/portfolio_800k_5m_500gb_epoch/best.pt`, iteration 2800.
- 5 pools par panel, 288 barres de 5 min, warmup 48, 240 decisions.
- Alignement : meme timestamp exact de premiere barre, pas seulement le meme
  epoch. C'est important : dans un epoch donne, les pools reels peuvent
  commencer a des heures differentes. Le groupement par `(epoch, half)` seul
  produisait des panels non alignes.
- Deux sources :
  - `reserved70` : les 70 pools du manifeste de test (7 lots) ;
  - `eval300` : les 300 pools de validation reserves, hors test strict.
- Deux variantes :
  - `random` : pools disponibles decoupes en panels de 5 sans recouvrement ;
  - `top5` : les 5 pools au plus gros volume moyen de la fenetre.
- Aucun TP/SL. `fee_scale=1.0`. Aucun entrainement sur le reel.
- `NET_t5` = moyenne trimmee 5-95 % des retours par panel.

## Resultats

| Source | Type | Panels | Fenetres | Mean % | Median % | NET_t5 % | Worst5 % | Positifs | DD | Switches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reserved70_random | random | 24 | 24 | +43,12 | +12,82 | **+38,99** | -9,56 | 83,3 % | 5,6 % | 16,9 |
| reserved70_top5 | top5 | 24 | 24 | +68,11 | +20,84 | **+51,88** | -6,81 | 79,2 % | 6,6 % | 18,2 |
| eval300_random | random | 182 | 138 | +96,80 | +24,47 | **+46,67** | -13,82 | 76,9 % | 7,1 % | 21,5 |
| eval300_top5 | top5 | 138 | 138 | +135,36 | +31,08 | **+61,84** | -13,22 | 78,3 % | 8,7 % | 49,1 |

## Effet du format K=5 vs K=1

Sur les **memes fenetres et les memes pools**, en evaluant chaque pool seul :

| Source | K | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|---:|
| reserved70_random | 1 | +11,70 | +0,29 | +7,11 | 53,3 % | 5,6 % |
| eval300_random | 1 | +18,14 | +0,00 | +5,15 | 38,9 % | 6,6 % |

Rappel : le test per-pool sur **tous** les episodes reels etait `NET_t5 -0,59 %`
(N0). Les fenetres alignees sont donc un sous-ensemble plus favorable, mais le
passage K=1 -> K=5 ajoute tout de meme beaucoup sur ces memes fenetres.

## Baselines (panels random)

Toutes les baselines ouvrent au warmup, centre 35 %, puis hold.

| Source | Policy | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---|---:|---:|---:|---:|---:|
| reserved70_random | first | -0,47 | +0,55 | -1,50 | 50,0 % | 12,3 % |
| reserved70_random | volume | +22,47 | +1,15 | +10,16 | 58,3 % | 11,0 % |
| reserved70_random | fee | -9,94 | -0,66 | -5,72 | 41,7 % | 19,1 % |
| reserved70_random | fee_tvl | +19,66 | +1,15 | +10,20 | 58,3 % | 14,1 % |
| eval300_random | first | -1,98 | -0,53 | -4,41 | 42,9 % | 15,9 % |
| eval300_random | volume | +4,16 | +1,64 | +2,32 | 62,6 % | 16,5 % |
| eval300_random | fee | -8,44 | -0,20 | -9,08 | 48,9 % | 24,3 % |
| eval300_random | fee_tvl | -1,08 | +1,00 | -2,47 | 56,0 % | 21,9 % |

Definitions : `first` = pool 0 ; `volume` = plus gros volume ; `fee` = plus
gros fee/volume ; `fee_tvl` = plus gros fees/TVL. Le modele bat nettement ces
baselines sur `NET_t5`.

## Lecture

1. **Le test K=5 aligne est positif** sur le checkpoint 2800, alors que le test
   per-pool etait N0. Ce n'est pas le meme format : le modele est entraine a
   choisir parmi 5 pools, pas a evaluer un pool isole.
2. **Le selecteur ajoute de la valeur** : sur les memes fenetres, K=5 fait
   +38,99 % (strict) et +46,67 % (eval300), contre +7,11 % et +5,15 % en K=1.
3. **Les baselines simples sont loin derriere** : +10,20 % au mieux sur le
   strict, +2,32 % sur eval300. Le modele ne fait pas juste "ouvrir le pool
   le plus liquide".
4. **Attention aux fenetres alignees** : seulement 24 panels stricts, et 138
   fenetres eval300. Elles sont concentrees sur des periodes ou au moins 5
   pools demarrent exactement ensemble, souvent des periodes tres actives.
   Le resultat est donc un signal fort, pas encore une preuve de profitabilite
   live.
5. **Le rendement absolu reste enorme** (+39 % a +62 % de NET_t5 sur 24 h).
   Il est probablement amplifie par les pools a tres haut rendement fee/TVL et
   par le plancher TVL de l'environnement. Il faut le confronter a v3 et au
   live paper avant de conclure.

## Limites

- 24 panels stricts seulement : insuffisant pour une conclusion statistique
  forte.
- Biais de selection des fenetres alignees : les pools doivent avoir un
  timestamp de depart identique.
- Pas de slippage/taxe d'execution supplementaire au-dela de l'environnement.
- Les queues de fees/TVL reelles sont plus extrêmes que le generateur v3.
- Aucun TP/SL, conformement a la phase 1.

## Prochaine etape

1. Entrainer le PPO 825k **from scratch** sur `synthetic_v3_500gb`.
2. Rejouer ce test K=5 aligned sur le nouveau checkpoint.
3. Comparer K=5 aligned + per-pool large + live paper.
4. Ne scaler 10M/50M/100M qu'apres un `NET_t5` reel positif sur plusieurs
   jeux de fenetres, pas seulement les 24 fenetres strictes.

## Commande

```bash
/home/legrandmonarqque/mg2/bin/python scripts/eval_real_k5_aligned.py \
  --checkpoint runs/portfolio_800k_5m_500gb_epoch/best.pt \
  --out runs/portfolio_eval_real_k5_aligned_best2800 \
  --compare-k1
```
