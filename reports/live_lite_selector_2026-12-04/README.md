# Live-lite : quel modele a ouvert la premiere position ? (2026-12-04)

## Correction

La premiere position reelle **MASK-SOL** n'a **pas** ete ouverte par :

- le modele d'execution single-pool 846k (`runs/best_execution_5m/model_best.pt`) ;
- le modele portfolio 1,5M (`runs/portfolio_ppo_clean_1_5m`).

Elle a ete ouverte par le **selecteur cross-pool** de production
(`runs/best_fee_corrected/selector_ensemble_5m.pt`), puis tenue avec un
**range 35 % centre statique, 1 h, sans TP, SL 5 % wallet**.

Les stats "medianes 0 / mean -0,41 % sur le 4 Go" que j'ai donnees plus tot
etaient celles du **modele portfolio multi-pool**, pas du selecteur live. Elles
ne sont donc **pas comparables**.

## Ce que fait chaque modele

| Modele | Role | Benchmark |
|---|---|---|
| Selecteur MLP v2 (5 571 params) | choisit les pools | top-5 portfolio, 312 pools, 36 j OOT |
| Execution 846k single-pool | largeur / side / timing sur 1 pool | per-pool, 5 319 pool-jours |
| Portfolio PPO 825k/1,5M | garde/reposition/switch multi-pool | 7 lots + 4 Go per-pool |
| Live-lite MASK | selecteur top-1 + 35 % statique 1 h | 1 seul trade reel |

Donc **non, ce n'est pas comparable** : le selecteur est cross-pool, l'execution
est single-pool, et le live-lite etait un top-1 statique sans TP/SL.

## Selecteur de production — chiffres existants

Test strict out-of-time, 312 pools, 36 jours, top-5, TP2/SL -0,5 :

| Portefeuille | Moyenne/jour | Mediane/jour | Jours 1-2 % | DD |
|---|---:|---:|---:|---:|
| Top-5 TP2/SL | **+0,977 %** | **+1,082 %** | **61,1 %** | **0,16 %** |
| Top-5 brut, sans TP/SL | +11,024 % | +2,812 % | 8,3 % | 2,20 % |
| Wallet brut | +10,847 % | +3,124 % | 8,3 % | 9,18 % |

Le selecteur a un **vrai edge de selection** en top-5 avec TP2/SL. Mais le
brut est porte par des outliers, et le live-lite **n'utilisait ni top-5, ni
TP/SL, ni l'execution 5 min**.

## Replay live-lite exact (approximatif)

Protocole : selecteur top-1 parmi 10 pools, range 35 % centre, tenu 24 h,
aucun TP/SL, frais reels.

| Jeu | n | Moyenne | Mediane | Trim5 | Positifs | DD | Worst5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 lots (28 trades) | 28 | **+17,80 %** | **+2,87 %** | **+9,81 %** | 53,6 % | 19,2 % | -47,3 % |
| 4 Go actifs (50 groupes) | 50 | **+20,97 %** | **-0,20 %** | **+6,12 %** | 44,0 % | 22,6 % | -66,5 % |
| 4 Go tous pools (50 groupes) | 50 | **-6,22 %** | **-0,20 %** | **-6,70 %** | 34,0 % | 20,5 % | -69,6 % |
| 7 lots + 4 Go actifs | 78 | **+19,83 %** | **-0,20 %** | **+7,97 %** | 47,4 % | 21,4 % | -66,5 % |

Lecture :

- sur les **pools actifs**, le live-lite top-1 a une moyenne/trim positives,
  mais une **mediane ~0**, un **DD de 22 %** et un worst-5 de **-66 %** ;
- sur **tous les pools 4 Go**, il perd : -6,22 % de moyenne, trim -6,70 % ;
- les 7 lots sont cherry-picked et tres volatils (mixed_3 +56 %, mixed_4 -59 %) ;
- le +3,79 % du live MASK est **un seul tirage** dans cette distribution, pas
  une preuve d'edge moyen.

## Conclusion

- Oui, j'ai compare le mauvais modele tout a l'heure : le live etait le
  **selecteur**, pas le portfolio PPO.
- Le selecteur a un edge **top-5 + TP2/SL** statistiquement solide dans le
  backtest 36 j.
- Le **live-lite 1 pool, 35 % statique, 1 h, sans TP/SL** est beaucoup plus
  fragile : mediane ~0, DD 20 %+, tail -66 %.
- Le modele single-pool 846k n'a pas ouvert la position ; ses stats per-pool
  mediane ~0 ne sont pas comparables au selecteur.
- Le vrai systeme a deployer serait **selecteur top-5 + execution 5 min +
  TP2/SL**, pas le live-lite mono-pool.

## Fichiers

- `scripts/eval_live_lite.py` : replay top-1 + 35 % statique.
- `runs/live_lite_top1/` : 7 lots + 50 groupes 4 Go tous pools.
- `runs/live_lite_active/` : 7 lots + 50 groupes 4 Go actifs.
- `reports/strategy_2026/final_test__README.md` : selecteur top-5 TP2/SL.
