# Meilleure execution 5 min — auto-width + uptime

Checkpoint PnL/uptime : `runs/best_execution_5m/model_best.pt`
= `runs/ppo_fee_autowidth_5m_pass1/model_best.pt` (iteration 10).

Checkpoint haute uptime : `runs/best_execution_5m/model_high_uptime.pt`
= `runs/ppo_fee_autowidth_5m_pass1/model.pt` (iteration 40).

## Recette

- Init : PPO fee pass1 (`runs/best_fee_corrected/model.pt`).
- Decisions **5 min** (288 pas), 64 envs, 1 episode/pool, 1 epoch.
- `withdraw_partial` masque ; premier open centre.
- **Auto-width** : la largeur est imposee par la volatilite recente :
  `target = clip(4 * vol_fast, 0.5 %, 35 %)`, puis on choisit la largeur
  discrete la plus proche. La tete width du modele est ignoree a l'execution.
- Reward : `capital_pct - loss_pct` + uptime :
  `in_range_bonus=0.2`, `out_of_range_penalty=1.0`,
  `reposition_penalty=0.005`, `flat_penalty=0.1`.

## Test 312 — execution 5 min, TP/SL par pool

| Checkpoint | OK | Net moyen | Mediane | > 0 | CVaR | Repos. | Uptime* | Position |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **model_best** | **312/312** | **+228,9 %** | **+0,5046 %** | **52,9 %** | **−20,1 %** | 67,1 | **80,6 %** | 97,4 % |
| model_high_uptime | 312/312 | +166,3 % | 0,0 % | 48,4 % | −17,3 % | 57,5 | **82,0 %** | 97,0 % |
| Ancien horaire + centrage | 312/312 | +50,4 % | +0,0146 % | 50,6 % | −60,3 % | 8,0 | ~51 % | — |

\* uptime conditionnel aux periodes avec position. En incluant le flat :
78,7 % (best) et 81,3 % (high uptime).

**Aucun timeout** sur 312 avec l'auto-width, contrairement aux modeles 5 min a
largeur fixe (41–99 timeouts).

## Comparaison

- L'auto-width ameliore fortement la mediane (+0,50 % vs +0,015 %), le CVaR
  (−20 % vs −60 %) et l'uptime (~81 % vs ~51 %).
- Mais il repositionne **57–67 fois par jour**. A 0,005 % par reposition, cela
  coute ~0,29–0,34 %/jour. Si le cout reel (frais + slippage + priority) depasse
  **~0,0075 % par reposition**, la mediane du model_best devient negative.
- Le checkpoint haute uptime (82 %) a une mediane nulle : plus d'uptime ne veut
  pas encore dire plus de PnL.

## Limites

- Le selecteur et la page 8085 sont encore bases sur l'execution horaire.
  L'integration 5 min demande de relabelliser les 5 319 pool-jours test et les
  26 255 pool-jours train (en cours pour le test).
- Le dashboard 8084 est en 24 pas horaires ; il ne peut pas servir ce modele
  tel quel.
- Le benchmark reste 5 min / pas bin-exact.
- Le cout de repositionnement n'est pas encore simule dans l'env ; seule la
  penalite de reward est presente. La sensibilite ci-dessus est un calcul
  post-hoc.

## Fichiers

- `model_best.pt` : meilleur score PnL/uptime (mediane +0,50 %).
- `model_high_uptime.pt` : uptime 82 %, mediane 0.
- `test_312_best.json`, `test_312_high_uptime.json`.
- Code : `scripts/train_ppo_fidelity_v2.py` (`--auto-width`),
  `meteora_lp/env.py` (uptime/flat/reposition).

## Sensibilite au cout de repositionnement

Le net affiche ne deduit pas le cout reel de repositionnement. Si on deduit
`cost_pct * repositions` du net par pool :

| Cout / reposition | Horaire centre (mediane) | Auto5m best (mediane) | Auto5m high-uptime (mediane) |
|---:|---:|---:|---:|
| 0,000 % | +0,015 % | **+0,505 %** | 0,000 % |
| 0,0025 % | +0,012 % | +0,221 % | −0,001 % |
| 0,005 % | +0,010 % | +0,207 % | −0,005 % |
| 0,010 % | −0,007 % | +0,048 % | −0,010 % |
| 0,020 % | −0,020 % | −0,020 % | −0,020 % |

Point mort : **0,0018 %/reposition** pour l'horaire centre,
**0,0075 %/reposition** pour l'auto5m best, **0** pour le high-uptime.
Autrement dit, l'auto5m best reste legerement positif jusqu'a ~1 bp par
reposition, mais devient negatif a 2 bps. C'est l'equilibre a surveiller :
beaucoup de petits gains, donc le cout d'execution est decisive.

## Pipeline

- `--auto-width` : largeur = `clip(4 * vol_fast, 0.5 %, 35 %)`, largeur
  discrete la plus proche.
- `--eval-reposition-cost` : deduit un cout par reposition dans la
  validation/test.
- Checkpoints Pareto : `model_best.pt` (score global),
  `model_best_uptime.pt`, `model_best_balanced.pt`.

## Portefeuille selecteur + execution 5 min

Le selecteur top-5 existant (entraine sur labels horaires) transfere bien sur
l'execution 5 min. Chiffres nets de **1 bp/reposition**, TP/SL par pool :

| Portefeuille | Moyenne / jour | Mediane | 1-2 % | 0-3 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|---:|
| Top-5 same-day | **+1,117 %** | +1,214 % | 62,7 % | 87,3 % | 87,3 % | 0,40 % |
| **Top-5 strict out-of-time** | **+0,933 %** | +1,052 % | **52,8 %** | 86,1 % | 86,1 % | 0,21 % |
| Top-3 strict out-of-time | +1,093 % | +1,113 % | 52,8 % | 86,1 % | 86,1 % | 0,51 % |
| Top-5 strict, cout 2 bp | +0,882 % | +0,883 % | 44,4 % | 86,1 % | 86,1 % | 0,22 % |
| Top-5 strict, cout 3 bp | +0,845 % | +0,804 % | 41,7 % | 83,3 % | 83,3 % | 0,23 % |
| Ancien horaire centre strict | +0,782 % | +0,860 % | 33,3 % | 88,9 % | 86,1 % | 0,00 % |

Le top-5 5 min fait passer la frequence 1-2 % de 33,3 % a **52,8 %** en strict
out-of-time, avec +0,933 %/jour et DD 0,21 %. A 2 bp/reposition il reste positif
(+0,882 %, 44,4 % dans 1-2 %), et a 3 bp encore (+0,845 %, 41,7 %). C'est le
meilleur systeme actuel.

La page **8085** utilise cette combinaison (selecteur 5 min + execution 5 min,
cout 1 bp). Le selecteur est maintenant entraine sur les labels 5 min.

Page mono-pool 5 min : **http://127.0.0.1:8086** (`PPO-auto5m`). Exemple
HIBER-SOL : net **−2,70 %**, wallet **+5,82 %**, frais 3,18 %, IL 5,86 %,
100 repositionnements, termine in-range — mieux que l'horaire centre
(−5,46 %) et l'ancien sell-only (−6,55 %).

Les labels 5 min du profil train24 (26 255 episodes) sont en cours de
generation pour réentraîner le sélecteur sur cette execution.
