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

## Fin du training — 2026-12-05 04:10

Le run est alle au bout des **2 896 iterations**.

- `done.json` : termine
- derniere validation (2896) : `NET_t5 +8,44 %`, equity 1,170, DD 3,76 %
- **meilleur checkpoint : iteration 950**
  - `val_net_t5 = +10,84 %`
  - `val_equity = 1,202`
  - `val_dd = 6,27 %`
  - 49,2 % d'episodes positifs
  - 5,9 repositionnements et 2,1 switches par episode

Le service est **inactive** (le run est termine). Il est encore `enabled` et
peut etre desactive pour eviter un demarrage inutile au prochain login.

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

## Test K=5 reel du best 950 (environnement corrige)

| Source | Panels | Mean % | Median % | NET_t5 % | Worst5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| reserved70 | 24 | +66,28 | +31,94 | **+54,86** | -6,42 | 79,2 % | 6,0 % |
| eval300 | 182 | +66,75 | +27,79 | **+49,28** | -8,24 | 76,9 % | 10,2 % |

Comparaison avec les checkpoints precedents, tous reevalues avec `fee_lag=0` :

| Checkpoint | reserved70 NET_t5 | eval300 NET_t5 |
|---|---:|---:|
| v2 best 2800 | +26,28 % | +42,33 % |
| v3 best 525 | +49,82 % | +38,71 % |
| **v3 best 950** | **+54,86 %** | **+49,28 %** |

Le best 950 est le meilleur des trois sur les deux jeux K=5.

## Test per-pool large du best 950

Le test per-pool K=1 sur 500 pools du 4 Go reste quasi nul :

- mean : **+1,92 %**
- median : 0,00 %
- **NET_t5 : -0,06 %**
- 14,2 % d'episodes positifs
- DD 2,57 %

Donc le modele reste un **selecteur K=5** : il gagne quand il peut choisir
parmi 5 pools, mais n'a pas d'edge en K=1 pool isole.

## Test large all-real du best 950

Sur **6 297 panels**, **1 781 fenetres**, 31 485 episodes (58 % du 4 Go) :

| Agregation | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|
| Par panel | +36,45 | +2,46 | **+19,32** | 66,1 % | 5,7 % |
| Par fenetre | +16,52 | +0,64 | **+8,63** | 61,3 % | — |

Comparaison avec le v2 best 2800, meme test large et meme environnement corrige :

| Checkpoint | Panel NET_t5 | Window NET_t5 |
|---|---:|---:|
| v2 best 2800 | +15,20 % | +6,69 % |
| **v3 best 950** | **+19,32 %** | **+8,63 %** |

Le gain v3 est reel mais modeste sur le large. Les mois sont tous positifs
(panel-level) : +31,0 % (2024-11), +40,1 % (2024-12), +48,6 % (2025-01),
+25,6 % (2025-02), +21,9 % (2025-03). L'edge reste concentre sur les periodes
actives et decroit apres janvier 2025.

## Suivi

- Dashboard local : `http://127.0.0.1:8080`
- Log : `runs/portfolio_825k_v3_500gb_epoch/service.log`
- Progression : `runs/portfolio_825k_v3_500gb_epoch/progress.json`
- Checkpoints : `latest.pt`, `best.pt`, `model.pt`
- Etat : **termine** (`done.json`), service inactive.
- Checkpoint a utiliser : `best.pt` (iteration 950).
- Le service est encore `enabled` ; on peut le desactiver pour eviter un
  demarrage inutile au prochain login.

## Prochaine étape

1. Attendre le test large all-real du best 950 (en cours).
2. Completer le rapport K=5 / per-pool.
3. Decider si on passe au live paper / scale, ou si on reprend un run v3 plus
   long avec une selection de checkpoint sur le reel K=5.
