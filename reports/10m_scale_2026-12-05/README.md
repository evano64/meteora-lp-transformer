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

## Fin de l'epoch — 2026-12-05 12:21

Le run a termine les **2 246 iterations** en ~6 h 55.

- derniere validation (2246) : `NET_t5 +8,37 %`, equity 1,190,
  11,7 repositionnements, 8,0 switches
- **meilleur checkpoint : iteration 325**
  - `val_net_t5 = +9,62 %`
  - `val_equity = 1,840`
  - DD 4,51 %
  - 43,8 % d'episodes positifs
  - 2,1 repositionnements, 0,4 switch

Le best est tombe tot (iteration 325), puis la politique est devenue plus
churny (8 switches en fin d'epoch) sans battre ce score.

## Test K=5 reel du 10M best 325

| Source | Panels | Mean % | Median % | NET_t5 % | Positifs | DD | Switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| reserved70 | 24 | +149,69 | +41,16 | **+85,50** | 87,5 % | 1,5 % | 0,5 |
| eval300 | 182 | +158,52 | +17,53 | **+64,39** | 74,7 % | 4,7 % | 3,6 |

Comparaison avec le 825k best 950 :

| Checkpoint | reserved70 NET_t5 | eval300 NET_t5 |
|---|---:|---:|
| 825k best 950 | +54,86 % | +49,28 % |
| **10M best 325** | **+85,50 %** | **+64,39 %** |

Le 10M fait nettement mieux en K=5, mais avec des rendements absolus tres
eleves et un switch quasi nul sur le strict : il tient probablement des pools
a tres haut fee/TVL. Le test large all-real permet de verifier.

## Test large all-real du 10M best 325

- **6 297 panels**, **1 781 fenetres**, 31 485 episodes (58 % du 4 Go)

| Agregation | Mean % | Median % | NET_t5 % | Positifs | DD |
|---|---:|---:|---:|---:|---:|
| Par panel | +71,22 | +1,11 | **+22,07** | 56,6 % | 2,7 % |
| Par fenetre | +25,83 | +0,27 | **+9,78** | 52,2 % | — |

Comparaison 825k best 950 vs 10M best 325, meme test large :

| Checkpoint | Panel NET_t5 | Window NET_t5 |
|---|---:|---:|
| 825k best 950 | +19,32 % | +8,63 % |
| **10M best 325** | **+22,07 %** | **+9,78 %** |

Le 10M ameliore le large, mais modestement : **+9,78 % window-level** et une
mediane de fenetre de seulement **+0,27 %**. Les gros chiffres strict/eval300
viennent de fenetres particulierement favorables ; l'edge large reste faible
et tres inegal.

## Test per-pool K=1 du 10M best 325

Sur 500 pools du 4 Go :

- mean : **+3,73 %**
- median : **0,00 %**
- **NET_t5 : +0,11 %**
- 9,2 % d'episodes positifs
- DD 1,28 %
- 0,7 repositionnement par episode

Le per-pool reste quasi nul : le 10M est toujours un selecteur K=5, pas un
modele K=1.

## Etat

- Service : `meteora-portfolio-10m-v3-distill-epoch.service` — **inactive,
  disabled**
- Run termine (`done.json`)
- Checkpoint a utiliser : `best.pt`, iteration 325
- Log : `runs/portfolio_10m_v3_distill_epoch/service.log`
- Test large all-real : termine

## Risques

- Le warm start est court : le 10M doit maintenant **depasser** le 825k, pas
  seulement l'imiter. C'est tout l'interet de l'epoch complet.
- Si la val stagne autour de 7–8 %, on pourra prolonger ou ajuster
  l'exploration, sans refaire une distillation longue.
- Le per-pool K=1 reste le point faible.

## Epoch 2 — fine-tune depuis best 325

L'epoch 1 a termine avec un best tot (iteration 325) puis une policy plus
churny. Pour l'epoch 2, on repart du best 325 avec un learning rate plus bas :

- run : `runs/portfolio_10m_v3_epoch2`
- init : `runs/portfolio_10m_v3_distill_epoch/best.pt` (iteration 325)
- 2 246 iterations (un epoch complet)
- `lr=5e-5` (au lieu de 1e-4), `ent_coef=0.005`
- pas de force-trade
- service : `meteora-portfolio-10m-v3-epoch2.service`
- val initiale : `+9,62 %` ; apres iteration 1 : `+9,53 %`
- ETA : ~7 h

Cette epoch doit repondre a la question : le best 325 peut-il encore
progresser, ou l'epoch 1 avait-elle deja converge ?

## Combien d'epochs ?

Un epoch ici = 2 246 updates x 512 panels x 240 pas = **~276 millions de
transitions**. Ce n'est pas un petit dataset RL.

- Les LLM ne font generalement pas des dizaines d'epochs sur un corpus fixe ;
  ils voient surtout beaucoup plus de tokens.
- En RL on compte plutot les **transitions / updates** que les epochs.
- 3 a 5 epochs sur ce dataset est un plafond raisonnable avant de changer les
  donnees, le curriculum ou l'algorithme.
- Des centaines d'epochs representeraient des semaines de calcul et un risque
  d'overfit au simulateur, sans garantie d'edge reel.

## Prochaine etape

1. Laisser l'epoch 2 tourner et voir si elle bat le best 325.
2. Si oui, eventuellement une epoch 3 ; si non, changer les donnees/le
   curriculum plutot que d'empiler les epochs.
3. Le per-pool K=1 reste nul (+0,11 %) : il faut un vrai signal K=1 ou un
   usage strictement K=5.
4. Le 10M best 325 est le meilleur checkpoint K=5 connu, mais pas encore un
   modele deployable.
