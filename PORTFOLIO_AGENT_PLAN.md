# Plan — agent de portefeuille 5 min, bout en bout

Objectif : un seul modele qui decide **toutes les 5 min** :
- garder la position (le plus souvent) ;
- repositionner le range dans le pool courant ;
- changer de pool ;
- retirer ;
avec un **SL wallet 5 %** dur, et un reward net de tous les couts.

Le modele actuel ne peut pas le faire : l'executeur 5 min est mono-pool, le
selecteur est separe, le routeur est horaire. On construit un agent qui possede
le timing, le range et le choix de pool.

## 1. Architecture

### Univers de pools
- Le selecteur horaire fournit le **top-K** (K = 5) des pools, avec un filtre
  taxe/launchpad/TVL/volume.
- L'agent 5 min peut choisir parmi ces K pools + la position courante.
- Le selecteur reste un **prior/feature** ; l'agent peut le contredire.

### Observation (toutes les 5 min)
Pour la position courante :
- pool, range, bin actif, in/out, distance aux bornes ;
- composition X/Y, valeur, PnL, fees gagnees, age, width/side/shape ;
- cout estime du prochain reposition/switch.

Pour chaque candidat du top-K :
- fees 5m/1h/4h/24h, fee/TVL, volume, turnover, swaps ;
- volatilite, rendement 5m/1h/4h/24h, RSI, EMA distance, drawdown/run-up ;
- TVL, bin step, age, taxe de transfert, launchpad, holders ;
- price impact estime pour notre taille, fees attendues pour notre taille ;
- score du selecteur.

Pour le portefeuille :
- cash, equity, distance au SL 5 %, turnover recent, budget gas/rent ;
- regime marche : SOL vol, volume/vol median des pools, heure.

### Actions
Factorisees :
- `keep` ;
- `reposition` (pool courant) : width (2/5/10/20/35 %), side (0/25/50/75/100 %),
  shape (spot/curve/bidask), allocation ;
- `switch` vers le candidat k : width/side/shape/allocation (ferme l'ancien,
  ouvre le nouveau) ;
- `withdraw` partiel/total.

`keep` doit etre l'action majoritaire. Le modele apprend le cout de switch et
peut rester des heures s'il n'y a pas d'edge.

### Reward
- `delta_equity_pct` par pas de 5 min : fees + IL + variation de prix.
- Moins le **cout reel** : fee pool, taxe token, slippage, priority fee, rent.
- Moins une **petite penalite de turnover** (pas une regle dure).
- Bonus uptime/in-range modere, penalite flat moderee.
- **Terminal** : si le wallet atteint -5 %, episode termine avec penalite.
- Le SL 5 % reste aussi un **monitor externe dur** en live.

### Modele
- Encodeur par pool (MLP) + attention sur le set de candidats (DeepSets /
  set transformer).
- Concat avec position courante + portefeuille + regime.
- Tetes : type d'action, pool cible, width, side, shape, allocation, value.
- 5 min ; taille raisonnable (pas 10M) ; l'experience 10M a overfit.

## 2. Donnees

Le point dur : il faut un **panel 5 min synchronise** des top-K pools.

- Pour chaque timestamp 5 min : features des K pools, barres de prix, volume,
  fees, TVL.
- Les donnees actuelles sont des episodes par pool ; il faut les aligner par
  timestamp et par pool.
- Les fees observees (fees_sol/volume_sol) sont deja dans les barres ; on peut
  calculer fee/TVL et fee attendue pour notre taille.
- Ajouter les metadata token : taxe de transfert, launchpad, holders, age.
- Stockage Parquet/DuckDB ; split par pool ; held-out 312 pools.

## 3. Entrainement

1. **BC / warm start** : imiter une politique keep-heavy + selecteur + executeur
   existant, pour eviter le churn initial.
2. **PPO cost-aware** : reward net, penalite de turnover. **Pas de TP/SL en training.**
   Evaluation phase 1 : **sans TP/SL** sur tous les lots. Phase 2 : ablation SL 5 % apres.

### Protocole corrige 2026-12-01

- **Warmup 48 barres** : la premiere decision a lieu apres l'historique, pour que
  volatilite et returns soient disponibles.
- **Pas d'ouverture forcee** : le modele peut choisir `withdraw` des le premier
  pas ; cash est une action neutre (pas de penalite cachee).
- **Candidat sur open** : le pool cible est echantillonne et log-probabilise
  aussi pour `open` (type 1 sans position), pas seulement pour `switch`.
- **BC selectif** : ouvrir seulement si l'edge de fees depasse le seuil et si le
  pool n'est ni dead/launchpad ni surtaxe ; sortir quand hors range ; pas de
  churn de reposition/switch en BC.
- **Validation held-out** : 128 panels synthetiques jamais utilises pour les
  gradients ; `val_equity`, `val_ret_pct`, `val_score = ret - 0.5*DD`,
  `val_positive_pct`, `val_dd_pct`, turnover. `best.pt` selectionne sur
  `val_score`.
- **Gate avant eval reelle** : `val_equity > 1.0`, `val_score > 0` et mieux que
  keep-only. Le reel (7 lots + 4 Go) reste **test uniquement**.
3. **Walk-forward** : train 70 % premiers jours, val 10 %, test 20 % + held-out
   pools ; pas de fuite de pool.
4. **Stress tests** : pump/dump, pool qui sort du range, taxe token, tx
   echouee, RPC lent.
5. **Comparaisons** : 1 h/35 %, top-5 selecteur, static hold, regle out-of-range.
6. **Paper 2–4 semaines** avant live.

## 4. Live

- Service 5 min : fetch top-K, features live (fees/volume/TVL/OHLCV), inference.
- Executeur multi-pool : open/reposition/switch/withdraw, rent, claims.
- SL 5 % wallet : monitor separe, priorite absolue.
- Fee harvester : claims + swap MASK→SOL.
- A 250 $ : 3 positions max ; 5 a 500–1 000 $.

## 5. Phases

### Phase 1 — panel + env
- Construire le panel 5 min top-K.
- Env multi-pool : position courante, switch, couts reels, reward net.
- Smoke test sur 100–200 pools.

### Phase 2 — modele + training
- Set transformer/DeepSets, BC + PPO.
- Eval held-out 312 pools, comparer aux baselines.
- Objectif : net > 1 h/35 % apres couts, reps/day controle, DD < 8 %.

### Phase 3 — live paper
- Service 5 min + executeur multi-pool en paper.
- 2–4 semaines ; verifier execution, slippage, taxe, RPC.

### Phase 4 — live 250 $
- 3 pools, SL 5 %, filtre taxe/launchpad.
- Scale 500–1 000 $ si net et DD tiennent.

## 6. Risques

- Data alignment / lookahead : le plus gros risque ; tests unitaires.
- Cout de switch surestime/sous-estime : mesurer en live.
- Overfit au regime 2024–2025 : walk-forward + 2026 paper.
- Le modele peut over-trader : BC keep-heavy + penalite + paper.
- Le SL 5 % peut etre gap-e : le monitor reste la securite, pas le modele.

## 7. Critere de succes

- Net apres couts > baseline 1 h/35 % sur held-out.
- Repos/jour < 8 en moyenne, sans bloquer les vrais retournements.
- DD < 8 %, SL 5 % respecte.
- Paper 2–4 semaines stable avant tout capital.
