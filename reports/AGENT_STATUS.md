# Statut du projet

Mise a jour : 2026-11-19

## Code integre

| Bloc | Fichiers | Etat |
|---|---|---|
| Features v2 | `meteora_lp/features_v2.py`, flags dans `env.py` | integre, 34 tests |
| Actions v2 (largeurs) | `meteora_lp/actions_v2.py`, `widths_v2` | integre, 41 tests |
| Reward | `env.py`, `hard_env.py`, `ppo.py` | integre, 19 tests |
| Execution | `meteora_lp/execution.py`, `execution_model` | integre, 62 tests |
| Predictive | `meteora_lp/predictive.py`, `predictive_head` | integre, 34 tests |
| Indexer source/RPC/decode/state | `meteora_lp/indexer/*`, `scripts/indexer/*` | modules prets, tests |
| Loader | `meteora_lp/loader.py`, cache LRU, shards | integre, 23 tests |
| Evaluation | `scripts/evaluate_selected.py` | legacy + v2, 33 tests |

Suite complete : **481 passed, 3 skipped, 420 subtests passed**.

## Training

- Run baseline : `runs/lp_v7_837k_30gb` — arrete a 351 iterations, checkpoint conserve.
- Run repris : `runs/lp_v7_837k_30gb_resume` — **29/650** au moment de la mise a jour.
- Dashboard : `https://advertisement-divorce-tickets-themes.trycloudflare.com`
- Le run courant utilise le mode legacy par defaut (`hedged`, features 35, actions 3/5/5/3).

## Donnees

- Reel : `runs/selected_dataset` — 115 pools, 108 Mo.
- Synthetique : `runs/synthetic_30gb` — 24 820 series, 30 Go.
- Shards : `runs/synthetic_30gb_shards` — 8,8 Go.
- Exact 2025 : plan février 2025 dans `reports/REAL_DATA_GAP_2025.md` et `reports/DATA_REQUEST_2025.md`.
  - 150 pools = ~72 tokens.
  - 49 pools crees en fevrier, 101 avant -> snapshots initiaux necessaires.
  - BigQuery 44-212 $, centre ~120 $, dry run obligatoire.
  - Blocage : etat initial des bins (Corvus ou replay).

## Reste a faire

1. Finir le run baseline repris.
2. Evaluer le checkpoint baseline.
3. Lancer un run v2 :
   `--features-v2 --widths-v2 --execution-model --predictive-head --reward-mode breakeven`.
4. Integrer multi-position / retrait partiel (phase 2).
5. Pilote data exacte LIBRA / fevrier 2025.
6. Dry run BigQuery + devis Corvus / datastore.
