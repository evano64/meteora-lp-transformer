# Audit exact-bin

Objectif : verifier ce qui est réellement reconstructible en **bin exact** pour
le benchmark `real_bars_full` (312 pools test / 5 319 episodes).

## Ce qui existe

- `bench_bins_<pool>.json` : **222 snapshots** de bins exacts
  (20 dans `runs/`, 196 dans `general_cache/`, 6 dans `general_cache_test/`).
- `runs/selected_dataset/tokens/*.json` : **119 tokens** avec `raw_bins` exacts
  et 8 640 barres 5 min (30 jours).
- `global_events/` : événements on-chain depuis l'epoch 704, permettant de
  rejouer les pools **créés pendant le scan**.

## Overlap avec les 312 pools test

| Source | Pools exacts | Overlap test 312 |
|---|---:|---:|
| `bench_bins_*.json` | 200 uniques | **4** |
| `selected_dataset` | 119 | **1** |
| Pools créés pendant le scan (replay events) | ~74 (audit precedent) | **74** |
| Pools sans snapshot initial | — | **238** |

## Conclusion

- Le benchmark 312 actuel est **fee-corrige mais pas bin-exact** : TVL plancher
  1000 SOL, bins synthétiques, swaps simules.
- **On ne peut pas rendre les 312 pools exacts** avec les données actuelles :
  238 pools n'ont pas de snapshot initial de bins, et il n'y a pas de state
  historique on-chain archive.
- On peut construire un **benchmark exact sur un sous-ensemble** :
  - 4 pools avec `bench_bins` + OHLCV exact ;
  - 74 pools test créés pendant le scan, reconstruits par events ;
  - 119 tokens `selected_dataset` (univers different, 30 jours, fees mean-field).

## Regle

Ne pas presenter le benchmark 312 comme bin-exact. Les chiffres exact-bin
doivent etre separes et labellises `exact subset`, avec le nombre de pools et
la periode. Le training exact-bin large n'est pas possible sans snapshots
historiques supplementaires ; le training exact-bin sur `selected_dataset` est
possible mais change d'univers.

## Harness exact-bin

`runs/best_execution_5m/model_eval.pt` est une copie du checkpoint 5 min avec
les metadonnees `env`/`train` attendues par `scripts/evaluate_selected.py`.
Elle passe `--check-config` (95 features, 7 tetes, d_model=128, 4 couches,
4 tetes). Pour un exact-bin **fidele a l'execution 5 min**, il faut encore
injecter dans ce harness : auto-width (`clip(4*vol_fast, ...)`), centrage des
nouveaux opens et `partial->total`.

Le dataset `runs/selected_dataset` (119 tokens, 8640 barres, raw_bins) est le
meilleur candidat pour un benchmark exact-bin complet, mais il change d'univers
et utilise un modele de fees mean-field.
