# Scale 10M — warm start court + un epoch — 2026-12-05

## Pourquoi

Le gate K=5 reel est positif :

- `reserved70` : NET_t5 **+54,86 %**
- `eval300` : NET_t5 **+49,28 %**
- all-real 6 297 panels : **+19,32 %** panel-level, **+8,63 %** window-level

Le per-pool K=1 reste nul (`-0,06 %` sur 500 pools), mais le format
d'entrainement est K=5.

## Ce qui a ete teste avant

1. **From scratch pur** : collapse no-trade en 9 iterations.
   `val_net_t5 = 0`, `reps = 0`.
2. **From scratch + withdraw interdit** : la politique perd
   `val_net_t5 -3,49 %`, equity 0,928, et apprend surtout a trader moins.
3. **Distillation longue rejetee** : imiter le 825k n'est pas le but.

Conclusion : sur v3, une ouverture naive perd (-7 a -8 % de NET_t5). Le PPO
from scratch n'a aucun signal positif a decouvrir ; `no-trade = 0` est un
minimum local trop fort.

## Strategie retenue

Un **warm start court** (pas un remplacement du training) :

- teacher : `runs/portfolio_825k_v3_500gb_epoch/best.pt`, iteration 950 ;
- 2 048 panels v3, 8 epochs de BC ;
- duree : **3 min 46 s** ;
- resultat BC : `val_net_t5 = +7,70 %`, equity 1,169, 4,9 repositionnements.

Puis **un epoch complet de PPO** sur les 500 Go :

- run : `runs/portfolio_10m_v3_distill_epoch`
- modele : `PortfolioPolicy(d=1408)` = **10 001 040 parametres**
- init : `runs/portfolio_10m_v3_bc_long/bc.pt`
- 2 246 iterations × batch 512 = **1 149 952 panels** (un epoch)
- `fee_scale=1.0`, **`fee_lag=0`**
- pas de force-trade, `ent_coef=0.01`
- selection : `NET_t5` sur 128 panels de validation
- pas de reel dans l'entrainement

## Etat

- Service : `meteora-portfolio-10m-v3-distill-epoch.service`
- Actif depuis 2026-12-05 05:20 CET
- Apres la premiere iteration : `val_net_t5 +7,51 %`, 5,9 repositionnements
- Rythme : ~11–14 s / iteration
- ETA : ~7 h pour l'epoch complet
- Log : `runs/portfolio_10m_v3_distill_epoch/service.log`

## Risques

- Le warm start est court : le 10M doit maintenant **depasser** le 825k, pas
  seulement l'imiter. C'est tout l'interet de l'epoch complet.
- Si la val stagne autour de 7–8 %, on pourra prolonger ou ajuster
  l'exploration, sans refaire une distillation longue.
- Le per-pool K=1 reste le point faible.

## Prochaine etape

1. Surveiller les validations 25 / 50 / 100.
2. Attendre le meilleur checkpoint de l'epoch.
3. Tester le 10M sur `reserved70`, `eval300`, all-real K=5.
4. Tester en per-pool large.
5. Comparer au 825k best 950 et decider du live paper / scale suivant.
