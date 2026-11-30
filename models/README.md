# Noms des modeles

Deux tailles, des noms simples :

- **Petit** = 837 137 parametres (3,2 Mo).
- **Grand** = 7 229 969 parametres (7,23 M, 28,9 Mo fp32) — c'est le « gros modele » dont on parle. Il n'est pas exactement a 8 M, mais on l'appelle Grand.

## Tableau

| Nom | Fichier | Taille | Mediane | Moyenne | % rentables | GTA6 | Usage |
|---|---|---|---|---|---|---|---|
| **Petit Base** | `models/petit_base.pt` | 837 k | 140,08 $ | 436,90 $ | 50 % | 466 $ | reference v4 |
| **Petit Specialiste** | `models/petit_specialiste.pt` | 837 k | 211,30 $ | 910,94 $ | 50 % | **4 549 $** | GTA6 / high-fee |
| **Grand Generaliste** | `models/grand_generaliste.pt` | 7,23 M | **257,33 $** | 738,30 $ | **60 %** | 1 971 $ | meilleur generaliste |
| **Grand Agressif** | `models/grand_agressif.pt` | 7,23 M | 189,94 $ | **1 028,99 $** | 50 % | 2 744 $ | meilleure moyenne / upside |
| Grand Stage2 | `models/archive_grand_stage2.pt` | 7,23 M | 223,56 $ | 325,83 $ | 60 % | 569 $ | archive, sur-appris |
| Grand Hard150 | `models/archive_grand_hard150.pt` | 7,23 M | 195,21 $ | 898,98 $ | 50 % | 2 620 $ | archive, sur-appris |

Benchmark fixe 10 tokens, 3 seeds. Les colonnes Mediane/Moyenne sont les resultats du transformeur.

## Etat du « gros modele »

- Architecture : `d_model=384`, 4 couches, 6 tetes, FFN 1536, 35 features, max_len 289.
- **Grand Generaliste** : stage 1, 1000 iterations sur le dataset general x20 (149 tokens). C'est le meilleur modele en **mediane** et en **% de tokens rentables** (60 %). Il bat v4 et Petit Specialiste en mediane.
- **Grand Agressif** : stage 1 + 50 iterations de fine-tuning sur les 6 tokens perdants (lr 2e-5). C'est la meilleure **moyenne** (1 029 $), avec GTA6 2 744 $, mihao 3 592 $, SPCX 2 848 $ ; mais Dacity 97 $ et cbBTC 283 $.
- **Stage2** (+700 iterations) et **Hard150** (150 iterations) sont des **archives sur-apprises** : ne pas les utiliser pour le benchmark final.
- Le gros modele **n'est plus en entrainement** ; les checkpoints sont figes.

## Quel modele choisir ?

1. **Par defaut / token typique** : **Grand Generaliste**.
2. **Maximiser la moyenne / l'upside** : **Grand Agressif**.
3. **GTA6 / pools high-fee** : **Petit Specialiste** (le petit modele reste le meilleur sur GTA6).
4. **Ne pas utiliser** : Stage2 et Hard150 (archives).

## Commandes

Benchmark rapide sur les 10 tokens fixes :

```bash
python scripts/benchmark_top_tokens.py \
  --checkpoint models/grand_generaliste.pt \
  --seeds 3 \
  --select "TTWO-SOL,GTA6-SOL,mihao-SOL,SPCX-SOL,DacityCoin-SOL,cbBTC-SOL,STONK-SOL,HYPE-SOL,MET-SOL,ANTHROPIC-SOL" \
  --out runs/bench_grand_generaliste.json
```

Reprendre un entrainement depuis un modele :

```bash
python scripts/train_general.py --init-checkpoint models/grand_generaliste.pt ...
python scripts/finetune_hard.py --checkpoint models/grand_generaliste.pt ...
```

## Fichiers de reference

- Rapport complet : `runs/OVERNIGHT_REPORT.md`
- Benchmarks : `runs/bench_v6_*_fixed.json`
- Dataset general : `runs/general_dataset/`
