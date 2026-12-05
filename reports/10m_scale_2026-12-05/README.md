# Scale 10M — 2026-12-05

## Pourquoi

Le gate K=5 reel est positif :

- `reserved70` : NET_t5 **+54,86 %**
- `eval300` : NET_t5 **+49,28 %**
- all-real 6 297 panels : **+19,32 %** panel-level, **+8,63 %** window-level

Le per-pool K=1 reste nul (`-0,06 %` sur 500 pools), mais le format
d'entrainement est K=5. On scale maintenant la capacité, pas le nombre de
donnees ni le format.

## Configuration

- Run : `runs/portfolio_10m_v3_500gb_epoch`
- Modele : `PortfolioPolicy(d=1408)` = **10 001 040 parametres**
- Dataset : `synthetic_v3_500gb`
- `fee_scale=1.0`, **`fee_lag=0`**
- 2 896 iterations, batch 512, minibatch 8192, PPO 4 epochs
- Reward `hedged`, `reward_scale=0.1`
- Selection : `NET_t5` sur 128 panels de validation synthetique
- Pas de reel dans l'entrainement

## Warm start

Le modele 10M ne peut pas reprendre directement le checkpoint 825k (formes
differentes). Deux tentatives :

1. **Net2net / zero-padding** : echec, la politique etait detruite
   (`NET_t5 -25,41 %` sur la val v3). Script supprime.
2. **Distillation du best 950 825k** : le 10M apprend les actions du teacher
   sur 512 panels v3, 8 epochs.

Resultat de la distillation seule :

- `val_net_t5 = +6,65 %`
- equity 1,211
- 4,0 repositionnements, 1,5 switches
- 34,4 % d'episodes positifs

Puis PPO fine-tune. Apres la premiere iteration :

- `val_net_t5 = +8,11 %`
- equity 1,235
- 4,0 repositionnements, 1,6 switches

## Etat

- Service : `meteora-portfolio-10m-v3.service`
- Actif depuis 2026-12-05 04:53 CET
- Rythme observe : ~12–15 s / iteration apres warmup
- ETA : ~10–12 h pour 2 896 iterations
- Checkpoints : `best.pt`, `latest.pt`, `model.pt`
- Log : `runs/portfolio_10m_v3_500gb_epoch/service.log`

## Attention

- Le 10M a ete initialise par **distillation du 825k**, pas from scratch.
- Le 825k best 950 est lui-meme un modele K=5 : le 10M doit apprendre a faire
  mieux, pas seulement imiter.
- Le per-pool K=1 reste le point faible ; un gain K=5 ne garantit pas un edge
  K=1.
- Ne pas deployer avant d'avoir reevalue le 10M sur le K=5 reel et le per-pool.

## Prochaine etape

1. Attendre le meilleur `NET_t5` synthetique.
2. Tester le 10M sur `reserved70`, `eval300`, all-real K=5.
3. Tester le 10M en per-pool large.
4. Comparer au 825k best 950 et decider du live paper / scale suivant.
