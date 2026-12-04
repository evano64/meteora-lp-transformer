# Training v3 — warm start v2 + fee_lag=0 — 2026-12-04

## Lancement

- Dataset : `/home/legrandmonarqque/meteora-data/synthetic_v3_500gb`
- Run : `runs/portfolio_825k_v3_500gb_epoch`
- Service : `meteora-portfolio-v3-epoch.service` (systemd user, auto-resume)
- Démarrage : 2026-12-04 19:15 CET
- Modèle : `PortfolioPolicy(d=400)`, **825 216 paramètres**
- 2 896 itérations, batch 512, batched env, epoch sampler
- Warm start : **init = best 2800 v2** (pas de BC ; le BC seul convergeait vers no-trade)
- `fee_scale=1.0`, **`fee_lag=0`** (environnement corrigé, sans lookahead)
- Reward : `hedged`, `reward_scale=0.1`, `reward_clip=50`, `ret_clip=50`
- Sélection : `NET_t5` sur 128 panels de validation synthétique
- Pas de réel dans l'entraînement (`--no-real`)

## État initial

Le BC seul (512 panels) convergeait vers une politique no-trade :
`val_net_t5 -0,52 %`, 0,4 repositionnement par épisode. Le run a donc été
relancé avec un **warm start sur le best 2800 v2**, puis fine-tune PPO avec
`fee_lag=0`.

Validation initiale du warm start sur v3 corrigé :

- `val_net_t5 = +7,24 %`
- `val_equity = 1,392`
- 6,2 repositionnements et 2,2 switches par épisode
- 40,6 % d'épisodes positifs

C'est une base beaucoup plus saine que le no-trade. Le PPO doit maintenant
améliorer cette politique sous le nouvel environnement corrigé.

Première validation PPO (iteration 25) : `val_net_t5 = +8,20 %`,
`val_equity = 1,365`, 4,6 repositionnements et 1,8 switches par épisode.
La politique ouvre donc toujours des positions et progresse.

## Reprise du 2026-12-04 23:37

Le service a ete reactive et a repris `latest.pt` a l'iteration **690**.
A 23:40, le run etait a l'iteration **696 / 2 896**, avec un rythme de ~7,1 s
par iteration, soit une ETA d'environ **4 h 20** (~04:00).

## Pause du 2026-12-04 20:49

Entrainement arrete proprement a l'iteration **691 / 2 896** (23,9 %).

- `latest.pt` : iteration 690, reprise possible ;
- `model.pt` : iteration 691 ;
- meilleur checkpoint : `best.pt`, iteration **525** ;
- meilleure validation : `NET_t5 = +9,80 %`, equity 1,203, DD 6,05 %,
  44,5 % d'episodes positifs ;
- derniere validation (iteration 675) : `NET_t5 = +7,94 %`.

Le service est **inactive** et **disabled** : il ne redemarrera pas au reboot.
Pour reprendre :

```bash
systemctl --user enable --now meteora-portfolio-v3-epoch.service
# ou
bash scripts/start_portfolio_epoch.sh
```

Le script reprend automatiquement `latest.pt`.

## Test K=5 reel du best 525 (environnement corrige)

| Source | Panels | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|---:|
| reserved70 | 24 | +59,68 | +31,42 | **+49,82** | 87,5 % | 5,1 % |
| eval300 | 182 | +51,69 | +24,55 | **+38,71** | 72,5 % | 9,9 % |

Comparaison avec l'ancien best 2800 v2, lui aussi reevalue avec `fee_lag=0` :

| Checkpoint | reserved70 NET_t5 | eval300 NET_t5 |
|---|---:|---:|
| v2 best 2800 | +26,28 % | +42,33 % |
| v3 best 525 | **+49,82 %** | +38,71 % |

Le fine-tune v3 ameliore fortement le test strict (24 panels), mais le test
eval300 est legerement inferieur. Le modele n'a tourne que 691 iterations ;
il faut reprendre l'entrainement avant de conclure.

## Suivi

- Dashboard local : `http://127.0.0.1:8080`
- Log : `runs/portfolio_825k_v3_500gb_epoch/service.log`
- Progression : `runs/portfolio_825k_v3_500gb_epoch/progress.json`
- Checkpoints : `latest.pt`, `best.pt`, `model.pt`
- Etat : **arrete et desactive** depuis 20:49.
- Reprise : `systemctl --user enable --now meteora-portfolio-v3-epoch.service`.
- Le service relance `start_portfolio_epoch.sh`, qui reprend `latest.pt`.

## Prochaine étape

1. Attendre la convergence / le meilleur `NET_t5` synthétique.
2. Rejouer le test K=5 aligné corrigé (`scripts/eval_real_k5_aligned.py`).
3. Rejouer le test per-pool large.
4. Comparer au checkpoint v2 et décider si on scale.
