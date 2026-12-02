# Vrai test reel per-pool — 7 lots + 4 Go (2026-12-02)

## Protocole

- Checkpoint : `runs/portfolio_ppo_clean_1_5m/best.pt`, iteration **1950**.
- **Aucun TP, aucun SL.**
- Aucun entrainement sur le reel.
- Chaque pool est evalue **seul** (K=1) sur **tous ses episodes reels**, puis on
  agrege par episode et par pool.
- 7 lots prevus : extreme, normal, stable, mixed_1..4 = **70 pools**.
- Dataset naturel 4 Go : **500 pools held-out**, hors 70 pools reserves, un
  episode par pool.

Pourquoi per-pool : les 7 lots sont des **ensembles de pools**, pas des panels
synchronises. Le resultat "portfolio 10 pools" n'est pas valide. Le per-pool
l'est.

## Resultats bruts

| Lot | Type | Pools | Episodes | Mean % | Median % | Pool median % | P25 | P75 | Worst5 | Positifs | DD | Repos | Switches | Fees |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| extreme | extreme | 10 | 58 | -9.07 | +0.00 | +0.00 | -11.51 | +0.00 | -82.36 | 15.5% | 18.7% | 4.5 | 1.9 | 0.3500 |
| normal | normal | 10 | 38 | -10.79 | +0.00 | -0.04 | -15.03 | +0.00 | -77.43 | 7.9% | 15.7% | 2.9 | 1.7 | 0.0542 |
| stable | stable | 10 | 346 | +23.77 | +0.00 | +0.00 | -0.69 | +5.70 | -8.86 | 39.3% | 4.1% | 1.6 | 0.7 | 0.2759 |
| mixed_1 | mixed | 10 | 172 | +183.82 | +0.00 | -0.94 | -7.00 | +0.00 | -45.13 | 12.8% | 10.5% | 2.8 | 1.4 | 3.2203 |
| mixed_2 | mixed | 10 | 246 | +22.41 | +0.00 | +0.00 | -2.26 | +0.25 | -20.14 | 26.0% | 8.0% | 2.3 | 1.1 | 0.3512 |
| mixed_3 | mixed | 10 | 170 | +143.26 | +0.00 | +0.00 | -0.13 | +131.83 | -53.16 | 40.6% | 8.9% | 2.9 | 1.5 | 1.6020 |
| mixed_4 | mixed | 10 | 196 | +23.91 | +0.00 | -0.67 | -7.90 | +0.00 | -37.13 | 10.7% | 10.8% | 2.9 | 1.5 | 0.4660 |
| **real_4gb** | **real_broad** | **500** | **500** | **-0.41** | **+0.00** | **+0.00** | **-5.07** | **+0.00** | **-71.57** | **11.6%** | **12.8%** | **3.1** | **1.8** | **0.1870** |

## Lecture

- **La mediane est 0,00 % sur tous les lots.** Le modele reste cash la plupart
  du temps. Il n'a pas d'edge robuste.
- Les **medians par pool** sont 0 ou legerement negatives (mixed_1 -0.94 %,
  mixed_4 -0.67 %, normal -0.04 %).
- Les moyennes positives (stable +23.8 %, mixed_1 +183.8 %, mixed_3 +143.3 %)
  sont **portees par des outliers de fees**. Exemple mixed_1 : moyenne +183.8 %,
  mediane 0 %, pool median -0.94 %, fees 3.22 SOL.
- Le test le plus representatif est le **4 Go** : **-0.41 % de moyenne,
  mediane 0 %, 11.6 % d'episodes positifs, worst5 -71.6 %, DD 12.8 %**.
- Le modele fait 1.6-4.5 repositions par episode : il ouvre parfois, perd en
  moyenne, et sort.

## Conclusion

Le +6 % de validation synthetique **ne se transfere pas** sur le reel. Le vrai
test per-pool montre :

- pas de rendement median positif ;
- pas de superiorite sur cash (0 %) ;
- une queue gauche severe ;
- des moyennes positives artificielles dues aux fees extremes.

Ce n'est **pas** un modele deployable. Il ne faut pas publier les +183 % ou
+143 % comme performance.

## Prochaines corrections

1. **Panels alignes K=5** : le modele a ete entraine avec K=5 candidats ; le
   test K=1 est hors distribution. Construire des panels reels synchronises par
   timestamp et evaluer en K=5.
2. **Winsoriser les fees** au p99.5 (~1.76 SOL/barre) ou p99.9 (~6.8 SOL) et
   plafonner le `fee_rate`, pour supprimer les explosions de simulation.
3. **Limiter le turnover** en eval (3-5 actions max) et comparer aux baselines
   cash / keep-only / heuristique sur les memes episodes.
4. **Corriger le generateur v3** : queue de fees reelle, TVL, et
   autocorrelation ; le 10x global ne suffit pas.
5. Ensuite seulement : ablation **SL 5 %**.

Le reel reste **test uniquement**.
