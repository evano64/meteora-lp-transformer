# Scale 10M — 2026-12-05

## Pourquoi

Le gate K=5 reel est positif :

- `reserved70` : NET_t5 **+54,86 %**
- `eval300` : NET_t5 **+49,28 %**
- all-real 6 297 panels : **+19,32 %** panel-level, **+8,63 %** window-level

Le per-pool K=1 reste nul (`-0,06 %` sur 500 pools), mais le format
d'entrainement est K=5. On scale la capacite, pas le nombre de donnees ni le
format.

## Distillation abandonnee

Le premier run 10M a ete initialise par distillation du best 950 825k.
C'etait une erreur de strategie : on veut que le 10M **decouvre** ses propres
strategies sur le dataset, pas qu'il imite le 825k. Le run a ete arrete et
archive dans `runs/portfolio_10m_v3_distill_aborted`.

## Configuration du run from scratch

- Run : `runs/portfolio_10m_v3_scratch_epoch`
- Modele : `PortfolioPolicy(d=1408)` = **10 001 040 parametres**
- Dataset : `synthetic_v3_500gb`
- **Aucun init, aucun teacher, aucun BC** : PPO depuis une initialisation
  aleatoire
- **Un epoch complet** : 2 246 iterations x batch 512 = 1 149 952 panels
  (dataset : 1 149 872 panels train)
- Batch 512, minibatch 8192, PPO 4 epochs
- `fee_scale=1.0`, **`fee_lag=0`**
- `ent_coef=0.02` pour favoriser l'exploration
- Reward `hedged`, `reward_scale=0.1`
- Selection : `NET_t5` sur 128 panels de validation synthetique
- Pas de reel dans l'entrainement

## Etat initial

Validation de la politique aleatoire avant PPO :

- `val_net_t5 = -0,71 %`
- `val_equity = 0,961`
- 2,4 repositionnements, 1,9 switches
- fees quasi nulles : la politique aleatoire n'est pas encore dans les ranges

C'est attendu. Le modele doit maintenant apprendre a ouvrir, choisir un pool,
choisir une largeur et rester in-range. Le vrai test est la progression de la
validation dans les prochaines centaines d'iterations.

## Etat

- Service : `meteora-portfolio-10m-v3-scratch.service`
- Actif depuis 2026-12-05 05:06 CET
- Rythme observe : ~12–15 s / iteration
- ETA : ~8–9 h pour un epoch complet (2 246 iterations)
- Checkpoints : `best.pt`, `latest.pt`, `model.pt`
- Log : `runs/portfolio_10m_v3_scratch_epoch/service.log`

## Risques

- Une politique aleatoire peut converger vers **no-trade** si l'edge de fees
  synthetique est trop faible. On surveille les `reps` et le `NET_t5` toutes
  les 25 iterations.
- Un seul epoch peut etre insuffisant pour un modele 10M from scratch. Si la
  val stagne, on prolongera ou on ajustera l'exploration, sans distillation.
- Le per-pool K=1 reste le point faible ; un gain K=5 ne garantit pas un edge
  K=1.

## Prochaine etape

1. Surveiller les premieres validations (25, 50, 100 iterations).
2. Si l'edge apparait, laisser finir l'epoch.
3. Tester le meilleur checkpoint sur `reserved70`, `eval300`, all-real K=5.
4. Tester en per-pool large.
5. Comparer au 825k best 950 et decider du live paper / scale suivant.
