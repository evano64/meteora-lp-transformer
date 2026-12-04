# Training v3 from scratch — 2026-12-04

## Lancement

- Dataset : `/home/legrandmonarqque/meteora-data/synthetic_v3_500gb`
- Run : `runs/portfolio_825k_v3_500gb_epoch`
- Service : `meteora-portfolio-v3-epoch.service` (systemd user, auto-resume)
- Démarrage : 2026-12-04 19:12 CET
- Modèle : `PortfolioPolicy(d=400)`, **825 216 paramètres**
- 2 896 itérations, batch 512, batched env, epoch sampler
- Warm start BC : **512 panels**, 8 epochs
- `fee_scale=1.0`, **`fee_lag=0`** (environnement corrigé, sans lookahead)
- Reward : `hedged`, `reward_scale=0.1`, `reward_clip=50`, `ret_clip=50`
- Sélection : `NET_t5` sur 128 panels de validation synthétique
- Pas de réel dans l'entraînement (`--no-real`)

## État initial

Après le BC, la validation est encore proche de zéro :

- `val_net_t5 = -0,52 %`
- `val_equity = 0,994`
- 0,4 repositionnement par épisode

C'est attendu : le BC est un warm start keep-heavy, le PPO doit maintenant
apprendre à ouvrir et à sélectionner les pools. La référence à battre est le
checkpoint v2 best 2800, mais celui-ci a été entraîné avec le lookahead fees :
la comparaison propre se fera sur le nouveau checkpoint.

## Suivi

- Dashboard local : `http://127.0.0.1:8080`
- Log : `runs/portfolio_825k_v3_500gb_epoch/service.log`
- Progression : `runs/portfolio_825k_v3_500gb_epoch/progress.json`
- Checkpoints : `latest.pt`, `best.pt`, `model.pt`
- Reprise automatique : le service relance `start_portfolio_epoch.sh`, qui
  reprend `latest.pt` s'il existe.

## Prochaine étape

1. Attendre la convergence / le meilleur `NET_t5` synthétique.
2. Rejouer le test K=5 aligné corrigé (`scripts/eval_real_k5_aligned.py`).
3. Rejouer le test per-pool large.
4. Comparer au checkpoint v2 et décider si on scale.
