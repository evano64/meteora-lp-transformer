# Calibration des fees synthetiques — 2026-12-02

## Constat

En comparant les barres reelles du dataset 4 Go et les panels synthetiques v2,
le rendement **fees / TVL** du synthetique est trop faible.

| Metrique (par barre 5 min) | Reel | Synthetique v2 | Ratio |
|---|---:|---:|---:|
| `fee / TVL` median | 0.0 | 0.0 | — |
| `fee / TVL` p75 | 1e-6 | 0.0 | — |
| `fee / TVL` p90 | 5.23e-4 | 4.1e-5 | ~12.8x |
| `fee / TVL` mean | 3.03e-3 | 3.0e-5 | ~100x |
| `fee / volume` mean | 4.72e-3 | 4.41e-3 | ~1.07x |
| `volume_sol` mean | 7.89 | 5.48 | ~1.4x |
| `tvl_sol` moyen (apres /70 et floor 50) | 70.3 | 796.7 | ~11x |

Le taux de fees par volume est proche. Le probleme est la **TVL** : la queue
haute du generateur (pools a 500k–3M USD) est trop grande par rapport aux pools
reels, donc une position de 1 SOL ne capte presque rien. Le generateur v2 a une
queue de fees trop fine : les vrais pools ont des pics de fees que le
synthetique ne reproduit pas.

## Correction appliquee

`SYNTH_FEE_SCALE = 10.0` dans `meteora_lp/portfolio_env.py` :

- applique **uniquement aux panels synthetiques** (`PanelDataset`) ;
- les panels reels (`RealPanelDataset`, eval 4 Go) restent a **1.0** ;
- le scale est stocke dans le panel (`fee_scale`), donc visible et traçable.

Ce n'est pas un reglage cache : c'est une calibration explicite entre le
synthetique et le reel, alignee sur le p90 `fee/TVL` (12.8x) avec une marge
conservatrice (10x).

## Effet sur la baseline heuristique

100 panels synthetiques held-out, politique `open` une fois puis `withdraw`
hors range, sans TP/SL :

| `fee_scale` | Equite | Ret % | DD % | Positifs | Repos |
|---:|---:|---:|---:|---:|---:|
| 1x | 0.9896 | -1.04 | 1.75 | 20 % | 0.39 |
| 2x | 0.9953 | -0.47 | 1.49 | 29 % | 0.42 |
| 5x | 0.9970 | -0.30 | 1.59 | 31 % | 0.44 |
| **10x** | **1.0016** | **+0.16** | **1.62** | **30 %** | **0.45** |
| 20x | 1.0145 | +1.45 | 1.46 | 31 % | 0.45 |
| 50x | 1.0511 | +5.11 | 1.21 | 33 % | 0.45 |

Le seuil de rentabilite de la baseline est autour de **8–10x**. C'est coherent
avec le ratio p90 observe.

## Effet sur le BC

BC 1024 panels, 8 epochs, validation 100 panels held-out :

| Version | Equite | Ret % | Median % | DD % | Positifs | Fees |
|---|---:|---:|---:|---:|---:|---:|
| synthetique 1x | 0.9798 | -2.02 | -0.17 | 3.37 | 50 % | 0.0013 |
| synthetique 10x | 0.9889 | -1.11 | **+0.92** | 4.05 | **59 %** | **0.0138** |

Le BC reste legerement sous cash en moyenne a cause de la queue de pertes, mais
la mediane devient positive et les fees sont 10x plus elevees. C'est un point de
depart viable pour le PPO, contrairement au BC a 1x qui apprenait surtout a ne
pas trader.

## Run relance

`runs/portfolio_ppo_fee10_1_5m` :

- 1 536 060 parametres ;
- BC 1024 panels + PPO 2000 iterations ;
- synthetique **10x** uniquement, aucun reel dans le training ;
- validation 128 panels held-out toutes les 25 iterations ;
- `best.pt` sur `val_score = ret - 0.5*DD` ;
- **aucun TP/SL** ;
- gate avant eval reelle : `val_equity > 1.0`, `val_score > 0`, mieux que
  keep-only.

## Limite

Le 10x est une calibration globale. Il ne reproduit pas encore la **queue de
fees** reelle (pics a 0.05–0.5 % de TVL sur certaines barres). Une v3 du
generateur devra modeliser cette queue et la distribution TVL reelle, au lieu
d'un simple facteur. Pour l'instant, le 10x permet de sortir du regime
"LP toujours perdante" sans regenerer les 500 Go.
